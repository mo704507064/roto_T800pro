#!/usr/bin/env python3
"""Find the clips of a ``roto run`` whose body is held off the ground or rests on it with more than the feet.

    contact_check.py OUT STEMS [--csv FILE] [--workers N] [--top N]

OUT is the directory of ``roto run`` and STEMS a stem list. roto reads a BVH clip as flat ground, so two kinds of
clip show in the robot trajectory itself, whatever their name and metadata say:

- floating: no foot is on the ground and the body does not fall. A frame floats when the lowest hull vertex of the
  foot bodies is more than CONTACT_Z above the ground and the vertical load g + a_z of the centre of mass (MuJoCo
  ``subtree_com``, smoothed over 3 frames, central differences) is at least FLOAT_LOAD of g; in the flight of a
  jump the load is near 0. It has two causes that the height tells apart. A human who stands on a box or a step
  the dataset does not record gives a robot that stands HIGH_Z or more in the air. roto holds a standing foot along
  the ground but not down on it, so a robot can also hover a few centimetres up, most where raised arms pull it
  towards targets above its reach.
- other contact: a body that is no foot lies on the ground: a knee, a hand, the pelvis. A frame has it when a floor
  sample of retarget_slots.npz is at most OTHER_Z above the ground, on a body outside the foot group (the foot
  bodies and their parent links) and, in the bind pose, at least NEAR_FOOT of the robot's height above the ground:
  the lower end of a shank hangs a few centimetres over the ground of a standing robot (3.8 cm on the G1) and is
  no knee. A hand that picks something up from the floor does so for a moment; a kneeling or sitting body for
  seconds.

Per clip it writes, with --csv: the longest run without a foot down (``air_s``), the longest floating run
(``float_s``) and the median height of the lowest foot vertex in the floating frames (``float_cm``), the longest
floating run at HIGH_Z or more (``high_s``), the median height of the lowest foot vertex over the frames that carry
load (``low_med_mm``: how high the clip stands above the ground), the fraction of the frames with a foot down in
which exactly one foot is down and the longest run of such frames (``single_frac``, ``single_s``: a clip on one
leg), the longest run and the fraction of frames with other contact (``other_s``, ``other_frac``), the body most
often lowest in those frames, and the lowest root height. It prints the counts over thresholds and four tables
of the --top motions (default 40): by their clips
that float HIGH_Z up for FLOAT_RUN or longer, by their clips that float FLOAT_RUN or longer at any height, by their
clips with other contact of OTHER_RUN or longer, and by their median ``other_s``; the first three count clips, so
one take of a motion that differs from the rest shows. Run it from the checkout.
"""
import argparse
import csv
import multiprocessing
import os
import statistics as st
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import mujoco
import numpy as np
from select_stems import motion

import roto

G = 9.81
CONTACT_Z = 0.02     # m, a foot with a hull vertex at most this above the ground is down
OTHER_Z = 0.03       # m, a body outside the foot group with a floor sample at most this above the ground rests on it
NEAR_FOOT = 0.08     # of the robot's height: a sample lower than this in the bind pose is by the foot, not a knee
FLOAT_LOAD = 0.5     # of g: a frame without a foot down and at least this vertical load floats
FLOAT_RUN = 0.4      # s, a floating run of this length counts in the tables
HIGH_Z = 0.10        # m, a floating foot at least this high stands on something, not in a hover
OTHER_RUN = 1.0      # s, an other-contact run of this length counts in the tables
CTX: dict = {}


def longest(flags: np.ndarray) -> int:
    run = best = 0
    for flag in flags:
        run = run + 1 if flag else 0
        best = max(best, run)
    return best


def check(stem: str) -> dict | None:
    date, key = stem.split("__", 1)
    npz = CTX["out"] / date / f"{key}.npz"
    if not npz.is_file():
        return None
    clip = np.load(npz)
    q, fps = clip["qpos"].astype(np.float64), float(clip["fps"])
    if len(q) < 5:
        return None
    model, data = CTX["model"], CTX["data"]
    body, local, foot, skip, names = CTX["body"], CTX["local"], CTX["foot"], CTX["skip"], CTX["names"]
    com_z = np.zeros(len(q))
    foot_z, other_z = np.zeros(len(q)), np.zeros(len(q))
    feet_down = np.zeros(len(q), dtype=int)
    other_body = np.zeros(len(q), dtype=int)
    for t in range(len(q)):
        data.qpos[:] = q[t]
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        com_z[t] = data.subtree_com[CTX["root"], 2]
        up = data.xmat.reshape(-1, 3, 3)[body, 2, :]                 # the world z row of each sample's body
        z = data.xpos[body, 2] + np.einsum("ij,ij->i", local, up)
        foot_z[t] = z[foot].min()
        feet_down[t] = sum(z[side].min() <= CONTACT_Z for side in CTX["sides"])
        rest = np.where(skip, np.inf, z)
        i = int(rest.argmin())
        other_z[t], other_body[t] = rest[i], body[i]
    pad = np.pad(com_z, 1, mode="edge")
    com_z = (pad[:-2] + pad[1:-1] + pad[2:]) / 3.0
    acc = np.zeros_like(com_z)
    acc[1:-1] = (com_z[2:] - 2.0 * com_z[1:-1] + com_z[:-2]) * fps * fps
    acc[0], acc[-1] = acc[1], acc[-2]
    air = foot_z > CONTACT_Z
    loaded = G + acc >= FLOAT_LOAD * G
    floating = air & loaded
    other = other_z <= OTHER_Z
    low = Counter(other_body[other].tolist()).most_common(1)
    return {"stem": stem, "frames": len(q), "air_s": round(longest(air) / fps, 3),
            "float_s": round(longest(floating) / fps, 3),
            "float_cm": round(float(np.median(foot_z[floating]) * 100), 1) if floating.any() else 0.0,
            "high_s": round(longest(floating & (foot_z >= HIGH_Z)) / fps, 3),
            "low_med_mm": round(float(np.median(foot_z[loaded]) * 1000), 1) if loaded.any() else 0.0,
            "single_frac": round(float((feet_down == 1).sum() / max(1, (feet_down >= 1).sum())), 4),
            "single_s": round(longest(feet_down == 1) / fps, 3),
            "other_s": round(longest(other) / fps, 3),
            "other_frac": round(float(other.mean()), 4), "other_body": names[low[0][0]] if low else "",
            "root_min": round(float(q[:, 2].min()), 3)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("stems", type=Path)
    ap.add_argument("--robot", default="assets/t800pro")
    ap.add_argument("--csv", type=Path)
    ap.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1))
    ap.add_argument("--top", type=int, default=40)
    args = ap.parse_args()
    robot = roto.load_robot(args.robot)
    model = mujoco.MjModel.from_xml_path(str(robot.model_path))
    sample_names = np.asarray(robot.slots["floor_body_names"]).astype(str)
    feet = [model.body(str(n)).id for n in robot.slots["foot_body_names"]]
    group = set(feet) | {int(model.body_parentid[b]) for b in feet}
    body = np.array([model.body(n).id for n in sample_names])
    local = np.asarray(robot.slots["floor_local_pos"], dtype=np.float64)
    data = mujoco.MjData(model)
    data.qpos[:3] = robot.slots["bind_root_pos"]                      # the bind pose: the robot stands
    data.qpos[3:7] = robot.slots["bind_root_quat"]
    for name, angle in zip(robot.slots["bind_joint_names"], robot.slots["bind_joint_qpos"], strict=True):
        data.qpos[model.jnt_qposadr[model.joint(str(name)).id]] = angle
    mujoco.mj_kinematics(model, data)
    stand = data.xpos[body, 2] + np.einsum("ij,ij->i", local, data.xmat.reshape(-1, 3, 3)[body, 2, :])
    by_foot = stand - stand.min() < NEAR_FOOT * float(np.ptp(stand))
    CTX.update(out=args.out, model=model, data=data, root=int(model.jnt_bodyid[0]), body=body, local=local,
               foot=np.isin(body, list(group)), skip=np.isin(body, list(group)) | by_foot,
               sides=[np.isin(body, [b, int(model.body_parentid[b])]) for b in feet],
               names={b: model.body(b).name for b in range(model.nbody)})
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
    print(f"{len(rows)} clips of {len(stems)} stems; foot group: "
          + ", ".join(sorted(model.body(b).name for b in group))
          + f"; {int((by_foot & ~np.isin(body, list(group))).sum())} samples of other bodies by the foot left out")
    for key in ("air_s", "float_s", "high_s", "low_med_mm", "other_s", "other_frac"):
        v = np.array([r[key] for r in rows])
        qs = np.percentile(v, [50, 90, 99, 99.9])
        print(f"  {key:11s} median {qs[0]:.3g}, p90 {qs[1]:.3g}, p99 {qs[2]:.3g}, p99.9 {qs[3]:.3g}, max {v.max():.3g}")
    hover = [r for r in rows if r["float_s"] >= FLOAT_RUN]
    print(f"  clips that float {FLOAT_RUN} s or longer: {len(hover)}, of which {HIGH_Z * 100:.0f} cm up or more: "
          f"{sum(r['high_s'] >= FLOAT_RUN for r in rows)}; with other contact of {OTHER_RUN} s or longer: "
          f"{sum(r['other_s'] >= OTHER_RUN for r in rows)}")
    if hover:
        qs = np.percentile([r["float_cm"] for r in hover], [10, 50, 90, 99])
        print(f"  height of the lowest foot vertex in the floating frames of those {len(hover)} clips, cm: "
              f"p10 {qs[0]:.1f}, median {qs[1]:.1f}, p90 {qs[2]:.1f}, p99 {qs[3]:.1f}")
    print("  clips by the height they stand above the ground (low_med_mm): "
          + ", ".join(f"over {mm} mm: {sum(r['low_med_mm'] > mm for r in rows)}" for mm in (10, 20, 30, 50)))
    by = defaultdict(list)
    for r in rows:
        by[motion(r["stem"].split("__", 1)[1])].append(r)

    def bodies(rs: list[dict]) -> str:
        c = Counter(r["other_body"] for r in rs if r["other_body"])
        return ", ".join(f"{b} {n}" for b, n in c.most_common(2))

    highs = sorted(((sum(r["high_s"] >= FLOAT_RUN for r in rs), m, rs) for m, rs in by.items()), key=lambda x: -x[0])
    print(f"motions by their clips that float {HIGH_Z * 100:.0f} cm up or more for {FLOAT_RUN} s or longer: clips / "
          "clips of the motion, longest such run s")
    for n, m, rs in highs[:args.top]:
        if n:
            print(f"  {n:4d} / {len(rs):4d}  {max(r['high_s'] for r in rs):6.2f}  {m}")
    floats = sorted(((sum(r["float_s"] >= FLOAT_RUN for r in rs), m, rs) for m, rs in by.items()), key=lambda x: -x[0])
    print(f"motions by their clips that float {FLOAT_RUN} s or longer: clips / clips of the motion, longest float s, "
          "median height cm of those clips")
    for n, m, rs in floats[:args.top]:
        if n:
            cm = st.median(r["float_cm"] for r in rs if r["float_s"] >= FLOAT_RUN)
            print(f"  {n:4d} / {len(rs):4d}  {max(r['float_s'] for r in rs):6.2f}  {cm:5.1f}  {m}")
    others = sorted(((sum(r["other_s"] >= OTHER_RUN for r in rs), m, rs) for m, rs in by.items()), key=lambda x: -x[0])
    print(f"motions by their clips with other contact of {OTHER_RUN} s or longer: clips / clips of the motion, "
          "median other_s, the lowest bodies")
    for n, m, rs in others[:args.top]:
        if n:
            print(f"  {n:4d} / {len(rs):4d}  {st.median(r['other_s'] for r in rs):6.2f}  {m}  [{bodies(rs)}]")
    med = sorted(((st.median(r["other_s"] for r in rs), m, rs) for m, rs in by.items() if len(rs) >= 4),
                 key=lambda x: -x[0])
    print("motions of 4 clips or more by their median other_s: median other_s, median fraction, clips, lowest bodies")
    for v, m, rs in med[:args.top]:
        if v > 0:
            print(f"  {v:6.2f}  {st.median(r['other_frac'] for r in rs):5.2f}  {len(rs):4d}  {m}  [{bodies(rs)}]")
    if args.csv is not None:
        with args.csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"{args.csv}: {len(rows)} rows")


if __name__ == "__main__":
    main()
