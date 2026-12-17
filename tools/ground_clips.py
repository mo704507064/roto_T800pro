#!/usr/bin/env python3
"""Lower the clips of a ``roto run`` whose robot hovers above the ground, into a new directory.

    ground_clips.py OUT DEST STEMS [--window S] [--workers N]

roto holds a standing foot along the ground but not down on it, so a robot can stand a few centimetres up: most
where raised arms pull it towards targets above its reach, and over whole clips whose source floor was estimated
low (contact_check.py lists them). This tool moves the root down, frame by frame, by a smooth floor offset; no
joint angle changes.

Per clip of STEMS, read from OUT/<date>/<key>.npz:

- the clearance of a frame is the height of the lowest floor sample of retarget_slots.npz on any body, the points
  roto keeps above the ground;
- a frame carries load when g + a_z of the centre of mass (MuJoCo ``subtree_com``, smoothed over 3 frames, central
  differences) is at least LOAD of g; the flight of a jump does not, and tells nothing of the floor. A frame tells
  of the floor when it and the EDGE frames on each side of it carry load, and its clearance is at most MAX_HOVER:
  more than that is no hover (a take-off, a landing, or a human on something);
- the offset is the smallest clearance of such frames within --window seconds (default 0.3), interpolated over the
  other frames, then averaged over the same window; it is never more than the clearance of its own frame, so no
  point goes under the ground, and a jump keeps its height above the lowered floor.

DEST/<date>/<key>.npz holds the fields of the source file with the root height of ``qpos`` less the offset and the
offset as ``ground_shift`` (m). DEST/ground.csv lists, per clip, the largest and the mean offset and the lowest
clearance after it. The source files stay as they are. Run it from the checkout.
"""
import argparse
import csv
import multiprocessing
import os
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

import roto

G = 9.81
LOAD = 0.5       # of g: a frame with at least this vertical load of the centre of mass stands on something
EDGE = 3         # frames: a loaded frame this near a frame without load is not used (the load is smoothed over time)
MAX_HOVER = 0.10  # m, a loaded frame with more clearance than this is not a hover and is not used
CTX: dict = {}


def offset(clear: np.ndarray, loaded: np.ndarray, half: int) -> np.ndarray:
    """The floor offset (T,) of clearances (T,) with the load mask (T,), for a window of 2 * half + 1 frames."""
    n = len(clear)
    pad = np.pad(loaded, EDGE, mode="edge")
    use = np.all(np.lib.stride_tricks.sliding_window_view(pad, 2 * EDGE + 1), axis=1) & (clear <= MAX_HOVER)
    if not use.any():
        return np.zeros(n)
    d = np.where(use, clear, np.inf)
    pad = np.pad(d, half, mode="constant", constant_values=np.inf)
    low = np.min(np.lib.stride_tricks.sliding_window_view(pad, 2 * half + 1), axis=1)
    known = np.isfinite(low)
    low = np.interp(np.arange(n), np.flatnonzero(known), low[known])
    pad = np.pad(low, half, mode="edge")
    smooth = np.mean(np.lib.stride_tricks.sliding_window_view(pad, 2 * half + 1), axis=1)
    return np.clip(np.minimum(smooth, clear), 0.0, None)


def ground(stem: str) -> dict | None:
    date, key = stem.split("__", 1)
    src = CTX["out"] / date / f"{key}.npz"
    if not src.is_file():
        return None
    clip = dict(np.load(src))
    q, fps = clip["qpos"].astype(np.float64), float(clip["fps"])
    model, data, body, local = CTX["model"], CTX["data"], CTX["body"], CTX["local"]
    clear, com_z = np.zeros(len(q)), np.zeros(len(q))
    for t in range(len(q)):
        data.qpos[:] = q[t]
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        com_z[t] = data.subtree_com[CTX["root"], 2]
        up = data.xmat.reshape(-1, 3, 3)[body, 2, :]
        clear[t] = (data.xpos[body, 2] + np.einsum("ij,ij->i", local, up)).min()
    if len(q) >= 3:
        pad = np.pad(com_z, 1, mode="edge")
        com_z = (pad[:-2] + pad[1:-1] + pad[2:]) / 3.0
        acc = np.zeros_like(com_z)
        acc[1:-1] = (com_z[2:] - 2.0 * com_z[1:-1] + com_z[:-2]) * fps * fps
        acc[0], acc[-1] = acc[1], acc[-2]
        loaded = G + acc >= LOAD * G
    else:
        loaded = np.ones(len(q), dtype=bool)
    shift = offset(clear, loaded, max(1, round(CTX["window"] * fps / 2)))
    q[:, 2] -= shift
    clip["qpos"] = q.astype(clip["qpos"].dtype)
    clip["ground_shift"] = shift.astype(np.float32)
    dst = CTX["dest"] / date / f"{key}.npz"
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **clip)
    tmp.replace(dst)
    return {"stem": stem, "frames": len(q), "shift_max_mm": round(float(shift.max() * 1000), 1),
            "shift_mean_mm": round(float(shift.mean() * 1000), 2),
            "clear_min_mm": round(float((clear - shift).min() * 1000), 2)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument("stems", type=Path)
    ap.add_argument("--robot", default="assets/t800pro")
    ap.add_argument("--window", type=float, default=0.3, help="s, the window of the floor offset")
    ap.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1))
    args = ap.parse_args()
    if args.dest.resolve() == args.out.resolve():
        ap.error("DEST must differ from OUT")
    robot = roto.load_robot(args.robot)
    model = mujoco.MjModel.from_xml_path(str(robot.model_path))
    names = np.asarray(robot.slots["floor_body_names"]).astype(str)
    CTX.update(out=args.out, dest=args.dest, window=args.window, model=model, data=mujoco.MjData(model),
               root=int(model.jnt_bodyid[0]), body=np.array([model.body(n).id for n in names]),
               local=np.asarray(robot.slots["floor_local_pos"], dtype=np.float64))
    stems = [ln.strip() for ln in args.stems.read_text().splitlines() if ln.strip()]
    args.dest.mkdir(parents=True, exist_ok=True)
    rows, t0 = [], time.monotonic()
    with multiprocessing.get_context("fork").Pool(args.workers) as pool:
        for i, row in enumerate(pool.imap(ground, stems, chunksize=16)):
            if row is not None:
                rows.append(row)
            if (i + 1) % 5000 == 0 or i + 1 == len(stems):
                print(f"grounded {i + 1}/{len(stems)} clips, {time.monotonic() - t0:.0f} s", file=sys.stderr,
                      flush=True)
    if not rows:
        raise SystemExit("no clip read")
    with (args.dest / "ground.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    top = np.array([r["shift_max_mm"] for r in rows])
    mean = np.array([r["shift_mean_mm"] for r in rows])
    print(f"{len(rows)} clips of {len(stems)} stems written to {args.dest}")
    for name, v in (("largest offset of a clip, mm", top), ("mean offset of a clip, mm", mean)):
        qs = np.percentile(v, [50, 90, 99, 99.9])
        print(f"  {name:30s} median {qs[0]:.3g}, p90 {qs[1]:.3g}, p99 {qs[2]:.3g}, p99.9 {qs[3]:.3g}, "
              f"max {v.max():.3g}")
    print("  clips lowered by more than " + ", ".join(f"{mm} mm: {int((top > mm).sum())}" for mm in (5, 10, 20, 50)))
    print(f"  lowest clearance after the offset: {min(r['clear_min_mm'] for r in rows):.2f} mm")


if __name__ == "__main__":
    main()
