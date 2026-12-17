#!/usr/bin/env python3
"""Find the clips of a ``roto run`` that the feet alone cannot carry: the zero-moment point against the feet.

    support_check.py OUT STEMS [--csv FILE] [--workers N] [--margin M] [--top N]

OUT is the directory of ``roto run`` and STEMS a stem list. roto's output is kinematic, and a source in which the
human sits on, hangs from or leans on something the dataset does not record gives a robot that could not stand
that way. For flat ground and no contact but the feet, the zero-moment point (ZMP) must lie in the support area.
Per frame the tool takes

- the centre of mass c of the robot (MuJoCo ``subtree_com``), smoothed over 3 frames, and its acceleration a by
  central differences;
- the ZMP of a point mass, (x, y) of c less c_z a_xy / (g + a_z); the rate of the angular momentum about c is left
  out, so fast arm and trunk swings shift the true ZMP by a few centimetres;
- the support area: the convex hull, on the ground, of every hull vertex of each foot body that has a vertex
  within CONTACT_Z of the ground (the foot bodies of retarget_slots.npz, its floor samples). It is the whole
  footprint of a foot that touches: a robot on its toes with its weight over the mid-foot counts as carried, since
  it only has to lower its heels;
- d, the distance of the ZMP outside that area, 0 inside. Frames with no foot vertex near the ground (flight) or
  with g + a_z under 0.3 g have no d.

Per clip it writes, with --csv, the frames with a d, the fraction of them with d over the margin (default 0.10 m),
the longest run of such frames in seconds, and the median and the 95th percentile of d. It prints the quantiles
over the clips, the clips over three run lengths, and the --top motions (default 60) of 6 clips or more by their
median fraction outside and by their median longest run. A large fraction or a long run is a body held where the
feet cannot hold it: a seat or a support the source had, or a pose the retarget gave that no robot keeps
(`kozak_dance`, a squat on one leg with the trunk leaning back, has a median fraction of 0.49 and a median run of
0.47 s). Short runs belong to runs, jumps and turns. Run it from the checkout.
"""
import argparse
import csv
import multiprocessing
import os
import statistics as st
import sys
import time
from collections import defaultdict
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial import ConvexHull, QhullError
from select_stems import motion

import roto

G = 9.81
CONTACT_Z = 0.02     # m, a foot with a hull vertex at most this above the ground is down
MIN_LOAD = 0.3       # of g: below this vertical load the frame is near free fall and has no ZMP
CTX: dict = {}


def outside(p: np.ndarray, pts: np.ndarray) -> float:
    """Distance of the point p (2,) outside the convex hull of pts (n, 2); 0 inside."""
    if len(pts) >= 3:
        try:
            pts = pts[ConvexHull(pts).vertices]           # counter-clockwise
        except QhullError:                                # collinear points: their two ends
            order = np.argsort(pts @ (pts.max(axis=0) - pts.min(axis=0)))
            pts = pts[order[[0, -1]]]
    if len(pts) >= 3:
        edge = np.roll(pts, -1, axis=0) - pts
        rel = p - pts
        if np.all(edge[:, 0] * rel[:, 1] - edge[:, 1] * rel[:, 0] >= 0):
            return 0.0
    a, b = pts, np.roll(pts, -1, axis=0)
    ab = b - a
    t = np.clip(np.einsum("ij,ij->i", p - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-12), 0.0, 1.0)
    return float(np.linalg.norm(p - (a + t[:, None] * ab), axis=1).min())


def check(stem: str) -> dict | None:
    date, key = stem.split("__", 1)
    npz = CTX["out"] / date / f"{key}.npz"
    if not npz.is_file():
        return None
    clip = np.load(npz)
    q, fps = clip["qpos"].astype(np.float64), float(clip["fps"])
    if len(q) < 5:
        return None
    model, data, feet, local = CTX["model"], CTX["data"], CTX["feet"], CTX["local"]
    com = np.zeros((len(q), 3))
    pts = []
    for t in range(len(q)):
        data.qpos[:] = q[t]
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        com[t] = data.subtree_com[CTX["root"]]
        world = [data.xpos[b] + loc @ data.xmat[b].reshape(3, 3).T for b, loc in zip(feet, local, strict=True)]
        pts.append([w[:, :2] for w in world if w[:, 2].min() <= CONTACT_Z])   # the footprint of each foot down
    pad = np.pad(com, ((1, 1), (0, 0)), mode="edge")
    com = (pad[:-2] + pad[1:-1] + pad[2:]) / 3.0
    acc = np.zeros_like(com)
    acc[1:-1] = (com[2:] - 2.0 * com[1:-1] + com[:-2]) * fps * fps
    acc[0], acc[-1] = acc[1], acc[-2]
    load = G + acc[:, 2]
    d = np.full(len(q), np.nan)
    for t in range(len(q)):
        if pts[t] and load[t] >= MIN_LOAD * G:
            d[t] = outside(com[t, :2] - com[t, 2] * acc[t, :2] / load[t], np.concatenate(pts[t]))
    ok = ~np.isnan(d)
    if not ok.any():
        return {"stem": stem, "frames": len(q), "support_frames": 0, "frac_out": 0.0, "run_s": 0.0,
                "d_med_cm": float("nan"), "d_p95_cm": float("nan")}
    out = np.where(ok, d, 0.0) > CTX["margin"]
    run = best = 0
    for flag in out:
        run = run + 1 if flag else 0
        best = max(best, run)
    return {"stem": stem, "frames": len(q), "support_frames": int(ok.sum()),
            "frac_out": round(float(out.sum() / ok.sum()), 4), "run_s": round(best / fps, 3),
            "d_med_cm": round(float(np.median(d[ok]) * 100), 2),
            "d_p95_cm": round(float(np.percentile(d[ok], 95) * 100), 2)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("stems", type=Path)
    ap.add_argument("--robot", default="assets/t800pro")
    ap.add_argument("--csv", type=Path)
    ap.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1))
    ap.add_argument("--margin", type=float, default=0.10, help="m, the ZMP this far outside the feet counts")
    ap.add_argument("--top", type=int, default=60)
    args = ap.parse_args()
    robot = roto.load_robot(args.robot)
    model = mujoco.MjModel.from_xml_path(str(robot.model_path))
    names = np.asarray(robot.slots["floor_body_names"]).astype(str)
    floor = np.asarray(robot.slots["floor_local_pos"], dtype=np.float64)
    foot_names = [str(n) for n in robot.slots["foot_body_names"]]
    CTX.update(out=args.out, model=model, data=mujoco.MjData(model), margin=args.margin,
               root=int(model.jnt_bodyid[0]), feet=[model.body(n).id for n in foot_names],
               local=[floor[names == n] for n in foot_names])
    stems = [ln.strip() for ln in args.stems.read_text().splitlines() if ln.strip()]
    rows, t0 = [], time.monotonic()
    with multiprocessing.get_context("fork").Pool(args.workers) as pool:
        for i, row in enumerate(pool.imap(check, stems, chunksize=16)):
            if row is not None:
                rows.append(row)
            if (i + 1) % 5000 == 0 or i + 1 == len(stems):
                print(f"checked {i + 1}/{len(stems)} clips, {time.monotonic() - t0:.0f} s", file=sys.stderr, flush=True)
    if not rows:
        raise SystemExit("no clip read")
    run = np.array([r["run_s"] for r in rows])
    frac = np.array([r["frac_out"] for r in rows])
    print(f"{len(rows)} clips of {len(stems)} stems; the ZMP counts as outside from {args.margin * 100:.0f} cm")
    for name, v in (("longest run outside, s", run), ("fraction of frames outside", frac)):
        qs = np.percentile(v, [50, 90, 95, 99, 99.9])
        print(f"  {name:28s} median {qs[0]:.3g}, p90 {qs[1]:.3g}, p95 {qs[2]:.3g}, p99 {qs[3]:.3g}, "
              f"p99.9 {qs[4]:.3g}, max {v.max():.3g}")
    print("  clips with a run of at least " + ", ".join(f"{s} s: {int((run >= s).sum())}" for s in (0.5, 1.0, 2.0)))
    by = defaultdict(list)
    for r in rows:
        by[motion(r["stem"].split("__", 1)[1])].append(r)
    for key, title in (("frac_out", "median fraction of frames outside"), ("run_s", "median longest run")):
        table = sorted(((st.median(r[key] for r in rs), m, rs) for m, rs in by.items() if len(rs) >= 6),
                       key=lambda x: -x[0])
        print(f"motions of 6 clips or more by their {title}: fraction outside, run s, clips over 1 s / clips")
        for _, m, rs in table[:args.top]:
            print(f"  {st.median(r['frac_out'] for r in rs):5.2f}  {st.median(r['run_s'] for r in rs):6.2f}  "
                  f"{sum(r['run_s'] >= 1.0 for r in rs):4d} / {len(rs):4d}  {m}")
    if args.csv is not None:
        with args.csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"{args.csv}: {len(rows)} rows")


if __name__ == "__main__":
    main()
