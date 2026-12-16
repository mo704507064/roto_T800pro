#!/usr/bin/env python3
"""Summarize a ``roto run`` output directory: which clips solved, which QA flags they carry, which joints hit their
velocity or position limits, and how far the feet lift against the source.

    summarize_run.py OUT [--robot ROBOT] [--bvh-root BVH_ROOT] [--lift-sample N] [--soma-rig RIG] [--csv FILE]
                     [--worst N]

OUT is the directory of ``roto run`` (``OUT/summary.jsonl`` and ``OUT/<date>/<key>.npz``); the last summary line of a
stem is its state. The tool prints

- the counts of the status, the stop reason and the QA flags;
- the largest hard-constraint violation over the clips;
- the median, 95th percentile and maximum over the clips of the QA measures of ground contact and smoothness;
- per joint, the clips in which it hit its velocity limit (``vel_cap_joints`` of the QA record);
- per joint, the fraction of all frames at a position limit and the clips with more than 5 % of their frames there
  (read from the ``qpos`` of every npz and the joint ranges of the robot MJCF);
- with ``--bvh-root`` (the tree of ``roto run --bvh-root``), the foot lift ratio of every clip: the height range of
  each robot foot body over the height range of its source ankle joint at the robot's scale, the mean of the two feet
  (a foot whose source range is under 3 cm does not count). 1 is a robot foot that rises as far as the human's. The
  range is over the whole clip, so a heel that lifts in a crouch counts like a step. This reads source clips again,
  so it takes at most ``--lift-sample N`` clips (default 300), evenly spaced in the sorted stems; 0 takes all;
- the ``--worst N`` clips (default 10) by the number of flags, then by ground slip.

``--csv FILE`` writes one row per clip. ROBOT defaults to assets/t800pro. Run it from the checkout.
"""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np

import roto
from roto.datasets import soma
from roto.kin import hinges

HARD = ("ground", "limit", "tendon", "velocity", "collision")
MEASURES = ("slip_cms", "ground_slip_cms_p95", "contact_disagree_cms_p95", "hover_mm_med", "jerk_p99", "root_acc_p99",
            "pen_max_mm", "selfcol_max_mm")
LIMIT_TOL = 1e-4       # rad, a hinge within this of a range end is at its limit
LIMIT_CLIP_FRAC = 0.05  # a clip counts for a joint with more than this fraction of its frames at the limit
MIN_SOURCE_LIFT = 0.03  # m, a foot whose source height range is below this has no lift ratio


def read_summary(out: Path) -> dict[str, dict]:
    """{stem: its last record} of OUT/summary.jsonl."""
    records = {}
    for line in (out / "summary.jsonl").read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            records[rec["stem"]] = rec
    return records


def stats(values: list[float]) -> str:
    v = np.array([x for x in values if x is not None and not math.isnan(x)])
    if not len(v):
        return "no value"
    return f"median {np.median(v):.3g}, p95 {np.percentile(v, 95):.3g}, max {v.max():.3g} ({len(v)} clips)"


def lift_ratio(q: np.ndarray, model: mujoco.MjModel, feet: list[int], heel: np.ndarray) -> float:
    """Mean over the feet of (height range of the robot foot body) / (height range of its source ankle joint); NaN
    when no foot has a source range of MIN_SOURCE_LIFT."""
    data = mujoco.MjData(model)
    z = np.zeros((len(q), len(feet)))
    for t in range(len(q)):
        data.qpos[:] = q[t]
        mujoco.mj_kinematics(model, data)
        z[t] = data.xpos[feet, 2]
    src = np.ptp(heel[:, :, 2], axis=0)
    ok = src >= MIN_SOURCE_LIFT
    return float((np.ptp(z, axis=0)[ok] / src[ok]).mean()) if ok.any() else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--robot", default="assets/t800pro")
    ap.add_argument("--bvh-root", type=Path, help="compute the foot lift ratio from the source clips of this tree")
    ap.add_argument("--lift-sample", type=int, default=300, help="clips of the foot lift ratio; 0: every clip")
    ap.add_argument("--soma-rig", type=Path, default=soma.RIG)
    ap.add_argument("--csv", type=Path, help="write one row per clip")
    ap.add_argument("--worst", type=int, default=10)
    args = ap.parse_args()

    records = read_summary(args.out)
    solved = {s: r for s, r in records.items() if r["status"] == "ok"}
    print(f"{args.out}: {len(records)} clips, {len(solved)} solved")
    print("status: " + ", ".join(f"{k} {n}" for k, n in Counter(r["status"] for r in records.values()).most_common()))
    if not solved:
        return
    reasons = Counter(r["reason"] for r in solved.values())
    print("stop reason: " + ", ".join(f"{k} {n}" for k, n in reasons.most_common()))
    flags = Counter(f for r in solved.values() for f in r["qa"]["flags"])
    clean = sum(not r["qa"]["flags"] for r in solved.values())
    print(f"QA flags: none on {clean} clips" + "".join(f", {k} {n}" for k, n in flags.most_common()))
    print("largest hard-constraint violation: " + ", ".join(
        f"{k} {max(r['max_violations'][k] for r in solved.values()):.2e}" for k in HARD))
    for key in MEASURES:
        print(f"  {key:26s} {stats([r['qa'].get(key) for r in solved.values()])}")

    capped = Counter(j for r in solved.values() for j in r["qa"]["vel_cap_joints"])
    print("joints at their velocity limit (clips): "
          + (", ".join(f"{j} {n}" for j, n in capped.most_common()) or "none"))

    robot = roto.load_robot(args.robot)
    model = mujoco.MjModel.from_xml_path(str(robot.model_path))
    joints, _, qadr = hinges(model)
    lo, hi = model.jnt_range[joints].T
    feet = [model.body(str(n)).id for n in robot.slots["foot_body_names"]]
    at_frames, frames, at_clips, rows = np.zeros(len(joints)), 0, np.zeros(len(joints), dtype=int), []
    step = 1 if args.lift_sample <= 0 else max(1, -(-len(solved) // args.lift_sample))
    for i, (stem, rec) in enumerate(sorted(solved.items())):
        date, key = stem.split("__", 1)
        npz = args.out / date / f"{key}.npz"
        row = {"stem": stem, "frames": rec["frames"], "reason": rec["reason"], "flags": " ".join(rec["qa"]["flags"]),
               "vel_cap_hits": rec["qa"]["vel_cap_hits"], "vel_cap_joints": " ".join(rec["qa"]["vel_cap_joints"]),
               **{k: rec["qa"].get(k) for k in MEASURES}, "at_limit": "", "lift_ratio": float("nan")}
        if npz.is_file():
            q = np.load(npz)["qpos"].astype(np.float64)
            at = (q[:, qadr] - lo < LIMIT_TOL) | (hi - q[:, qadr] < LIMIT_TOL)
            at_frames += at.sum(axis=0)
            frames += len(q)
            hit = at.mean(axis=0) > LIMIT_CLIP_FRAC
            at_clips += hit
            row["at_limit"] = " ".join(model.joint(int(j)).name for j in joints[hit])
            if args.bvh_root is not None and i % step == 0:
                bvh = args.bvh_root / date / f"{key}.bvh"
                if bvh.is_file():
                    heel = soma.load_clip(bvh, robot, args.soma_rig).source.heel
                    row["lift_ratio"] = lift_ratio(q, model, feet, heel)
        rows.append(row)
    print(f"joints at a position limit ({frames} frames of {len(rows)} clips; fraction of frames, clips over "
          f"{LIMIT_CLIP_FRAC:.0%}):")
    for i in np.argsort(-at_frames):
        if at_frames[i] > 0:
            print(f"  {model.joint(int(joints[i])).name:24s} {at_frames[i] / frames:6.1%}  {at_clips[i]} clips")
    if args.bvh_root is not None:
        print("foot lift ratio (robot foot rise over source ankle rise): " + stats([r["lift_ratio"] for r in rows]))

    rows.sort(key=lambda r: (-len(r["flags"].split()), -(r["ground_slip_cms_p95"] or 0.0)))
    print(f"worst {min(args.worst, len(rows))} clips by flags, then ground slip:")
    for r in rows[:args.worst]:
        print(f"  {r['stem']}: flags [{r['flags']}], reason {r['reason']}, ground slip p95 "
              f"{r['ground_slip_cms_p95']:.3g} cm/s, lift ratio {r['lift_ratio']:.2f}, at limit [{r['at_limit']}]")
    failed = sorted(s for s, r in records.items() if r["status"] != "ok")
    if failed:
        print(f"not solved ({len(failed)}): " + ", ".join(f"{s} ({records[s]['status']})" for s in failed[:20]))
    if args.csv is not None:
        with args.csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"{args.csv}: {len(rows)} rows")


if __name__ == "__main__":
    main()
