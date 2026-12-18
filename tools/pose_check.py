#!/usr/bin/env python3
"""Find the clips of a ``roto run`` in which a joint goes where the motion cannot have asked it to.

    pose_check.py OUT STEMS LIMITS [--csv FILE] [--margin DEG] [--top N] [--workers N]

OUT is the directory of ``roto run`` (or of ground_clips.py), STEMS a stem list, LIMITS a rule file of the robot.

A hip of three hinges reaches the same thigh direction with two sets of angles: the plain one, and one with the
roll and the yaw turned far round. Where the limits of the robot are wide enough for the second, the solver can
slide into it in a deep crouch and stay there: the left hip pitch of the G1 at +165 degrees, its hip roll at 160.
Such a clip passes every other check of this fork: nothing is in the ground, no limit is exceeded, the feet carry
the pose. The joint ranges of the robot say what the motors can do; LIMITS says what a person's motion can ask for.

LIMITS holds one rule per line, ``REGEX LO HI`` in degrees, with ``-`` for no bound; ``#`` starts a comment. A rule
applies to every joint whose name the regex matches (re.search). A clip is reported when a joint is below LO or
above HI by more than --margin degrees (default 0.5) in any frame.

It prints, per joint with a rule, the smallest and the largest angle over all clips, the clips beyond each bound and
the --top clips (default 3) nearest to or beyond each bound, so that a rule can be set from what the run holds; then
the clips to drop. --csv writes them (stem, joint, angle_deg, bound_deg, frames: the worst joint of the clip) for
``train_stems.py --pose``.
"""
import argparse
import csv
import multiprocessing
import os
import re
import sys
from pathlib import Path

import numpy as np

OUT: Path = Path()


def read(stem: str) -> tuple[str, np.ndarray, np.ndarray, list[str]] | None:
    date, key = stem.split("__", 1)
    npz = OUT / date / f"{key}.npz"
    if not npz.is_file():
        return None
    clip = np.load(npz)
    q = np.degrees(clip["qpos"][:, 7:].astype(np.float64))
    return stem, q.min(axis=0), q.max(axis=0), [str(n) for n in clip["joint_names"][1:]]


def frames_beyond(stem: str, j: int, lo: float, hi: float) -> int:
    date, key = stem.split("__", 1)
    q = np.degrees(np.load(OUT / date / f"{key}.npz")["qpos"][:, 7 + j].astype(np.float64))
    return int(((q < lo) | (q > hi)).sum())


def load_rules(path: Path) -> list[tuple[str, float, float]]:
    rules = []
    for n, line in enumerate(path.read_text().splitlines(), 1):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 3:
            raise SystemExit(f"{path}:{n}: expected REGEX LO HI, got {line!r}")
        rules.append((parts[0], -np.inf if parts[1] == "-" else float(parts[1]),
                      np.inf if parts[2] == "-" else float(parts[2])))
    if not rules:
        raise SystemExit(f"{path}: no rule")
    return rules


def main() -> None:
    global OUT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("stems", type=Path)
    ap.add_argument("limits", type=Path)
    ap.add_argument("--csv", type=Path)
    ap.add_argument("--margin", type=float, default=0.5)
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1))
    args = ap.parse_args()
    OUT = args.out
    rules = load_rules(args.limits)
    stems = [ln.strip() for ln in args.stems.read_text().splitlines() if ln.strip()]
    with multiprocessing.get_context("fork").Pool(args.workers) as pool:
        got = []
        for k, r in enumerate(pool.imap(read, stems, chunksize=64)):
            if r is not None:
                got.append(r)
            if (k + 1) % 20000 == 0:
                print(f"  {k + 1}/{len(stems)} clips", file=sys.stderr, flush=True)
    if not got:
        raise SystemExit("no clip read")
    names = got[0][3]
    got = [g for g in got if g[3] == names]
    lo = np.array([g[1] for g in got])
    hi = np.array([g[2] for g in got])
    read_stems = [g[0] for g in got]
    print(f"{len(got)} clips of {len(stems)} stems; rules of {args.limits}; a joint is beyond a bound by more than "
          f"{args.margin:g} deg")
    bound = {}
    for j, name in enumerate(names):
        for pattern, a, b in rules:
            if re.search(pattern, name):
                bound[j] = (a, b)       # the last matching rule holds
    unused = [p for p, _, _ in rules if not any(re.search(p, n) for n in names)]
    if unused:
        print("rules that match no joint: " + ", ".join(unused))
    worst: dict[int, tuple[float, int, float]] = {}    # clip index -> (excess, joint, angle)
    width = max(len(names[j]) for j in bound) if bound else 0
    print(f"\n{'joint'.ljust(width)}  {'bounds':>15}  {'min':>7}  {'clips':>6}  {'max':>7}  {'clips':>6}")
    tops = []
    for j, (a, b) in sorted(bound.items()):
        below, above = np.flatnonzero(lo[:, j] < a - args.margin), np.flatnonzero(hi[:, j] > b + args.margin)
        fmt = lambda v: "-" if not np.isfinite(v) else f"{v:g}"    # noqa: E731
        print(f"{names[j].ljust(width)}  {fmt(a) + ' to ' + fmt(b):>15}  {lo[:, j].min():7.1f}  {len(below):6d}  "
              f"{hi[:, j].max():7.1f}  {len(above):6d}")
        for i in below:
            if a - lo[i, j] > worst.get(i, (0.0, 0, 0.0))[0]:
                worst[i] = (a - lo[i, j], j, lo[i, j])
        for i in above:
            if hi[i, j] - b > worst.get(i, (0.0, 0, 0.0))[0]:
                worst[i] = (hi[i, j] - b, j, hi[i, j])
        if args.top > 0:
            low = ", ".join(f"{read_stems[i]} {lo[i, j]:.1f}" for i in np.argsort(lo[:, j])[:args.top])
            high = ", ".join(f"{read_stems[i]} {hi[i, j]:.1f}" for i in np.argsort(-hi[:, j])[:args.top])
            tops.append(f"{names[j]}\n  lowest: {low}\n  highest: {high}")
    if tops:
        print(f"\nthe {args.top} clips with the lowest and the highest angle of each joint")
        print("\n".join(tops))
    rows = []
    for i, (_, j, angle) in sorted(worst.items(), key=lambda kv: -kv[1][0]):
        a, b = bound[j]
        rows.append((read_stems[i], names[j], f"{angle:.1f}", f"{a if angle < a else b:g}",
                     frames_beyond(read_stems[i], j, a - args.margin, b + args.margin)))
    print(f"\n{len(rows)} clips to drop" + (":" if rows else ""))
    for r in rows[:200]:
        print(f"  {r[0]}  {r[1]} {r[2]} (bound {r[3]}), {r[4]} frames")
    if len(rows) > 200:
        print(f"  and {len(rows) - 200} more")
    if args.csv is not None:
        with args.csv.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["stem", "joint", "angle_deg", "bound_deg", "frames"])
            w.writerows(rows)


if __name__ == "__main__":
    main()
