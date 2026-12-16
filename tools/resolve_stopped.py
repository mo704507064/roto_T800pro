#!/usr/bin/env python3
"""Solve again, with a larger iteration budget, the clips of a ``roto run`` that stopped at ``max_iter``.

    resolve_stopped.py OUT --bvh-root BVH_ROOT [--robot ROBOT] [--soma-rig RIG] [--max-iter N] [--workers W]

``roto run`` gives the SQP 30 iterations. A clip that uses them all before the stationarity test holds carries the
QA flag ``stop``; jumps and other fast clips do so most often. Its trajectory holds every hard constraint (every
iterate of the solver does), but the cost can still fall. This tool reads ``OUT/summary.jsonl``, takes the clips
whose last record has the reason ``max_iter``, solves each again with ``SqpConfig(max_iter=N)`` (default 120), writes
the npz over the old one and appends the new record to ``OUT/summary.jsonl``, as ``roto run`` does. The record and
the ``info`` of the npz hold ``max_iter`` beside the fields of ``roto run``. The warm start is the same, so the
first 30 iterations repeat those of ``roto run``.

ROBOT defaults to assets/t800pro and RIG to the rig of ``roto prepare``. Run it from the checkout, with the robot
directory as it was for the run.
"""
import argparse
import json
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import roto
from roto import kin
from roto.datasets import soma
from roto.retarget.clip import clip_robot, versions, write_npz
from roto.retarget.qa import clip_qa


def solve_again(job: tuple[str, str, str, str, str, int]) -> dict:
    """Solve the clip of ``job`` = (stem, bvh, out npz, robot, rig, max_iter) and write its npz -> its record."""
    stem, bvh, out, robot_name, rig, max_iter = job
    t0 = time.perf_counter()
    robot = roto.load_robot(robot_name)
    clip = soma.load_clip(bvh, robot, rig)
    q, info = roto.solve(roto.build_problem(clip, robot), roto.SqpConfig(max_iter=max_iter))
    info.update({"versions": versions(robot, clip.files), **clip.info, "max_iter": max_iter})
    model = kin.load_model(robot.model_path)
    rec = dict(stem=stem, status="ok", frames=info["frames"], seconds=round(time.perf_counter() - t0, 2),
               solve_seconds=info["time_s"], iterations=info["iterations"], reason=info["reason"],
               max_violations=info["max_violations"], max_iter=max_iter,
               qa=clip_qa(q, info, clip.source, model, clip_robot(clip, robot).slots, clip.ground))
    info["qa"] = rec["qa"]
    write_npz(out, qpos=q.astype(np.float32), fps=np.float64(info["fps"]), stem=np.asarray(stem),
              joint_names=np.asarray([model.joint(j).name for j in range(model.njnt)]),
              info=np.asarray(json.dumps(info)), **(clip.arrays(info) if clip.arrays else {}))
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--bvh-root", type=Path, required=True)
    ap.add_argument("--robot", default="assets/t800pro")
    ap.add_argument("--soma-rig", type=Path, default=soma.RIG)
    ap.add_argument("--max-iter", type=int, default=120)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    records = {}
    for line in (args.out / "summary.jsonl").read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            records[rec["stem"]] = rec
    stopped = sorted(s for s, r in records.items() if r["status"] == "ok" and r["reason"] == "max_iter"
                     and r.get("max_iter", 0) < args.max_iter)
    print(f"{args.out}: {len(records)} clips, {len(stopped)} stopped at max_iter under {args.max_iter} iterations")
    jobs = []
    for stem in stopped:
        date, key = stem.split("__", 1)
        jobs.append((stem, str(args.bvh_root / date / f"{key}.bvh"), str(args.out / date / f"{key}.npz"),
                     args.robot, str(args.soma_rig), args.max_iter))
    left = 0
    with get_context("spawn").Pool(min(args.workers, max(len(jobs), 1))) as pool, \
            (args.out / "summary.jsonl").open("a") as summary:
        for rec in pool.imap_unordered(solve_again, jobs):
            summary.write(json.dumps(rec) + "\n")
            summary.flush()
            old = records[rec["stem"]]
            left += rec["reason"] == "max_iter"
            print(f"  {rec['stem']}: {old['iterations']} -> {rec['iterations']} iterations, {rec['reason']}, "
                  f"flags {old['qa']['flags']} -> {rec['qa']['flags']}, {rec['seconds']} s")
    print(f"{len(jobs) - left} of {len(jobs)} clips now stop before the budget, {left} still at max_iter")


if __name__ == "__main__":
    main()
