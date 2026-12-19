#!/usr/bin/env python3
"""Is a retargeted dataset mirror symmetric? Compare each clip with its mirrored copy, joint by joint.

    mirror_balance_any4hdmi.py DATASET [--sample N] [--suffix _M] [--seed S] [--workers N]

DATASET is an any4hdmi dataset directory (it holds manifest.json) that holds clips and their mirrored copies: the
same name with --suffix before ``.npz`` (BONES-SEED: ``_M``). The source of such a pair is one human motion and its
mirror image, so a retargeter that treats both sides alike gives, frame by frame,

    right joint of the mirrored clip  =  sign * left joint of the original clip

with sign +1 for a joint whose axis keeps its sense under the mirror (pitch, knee, elbow) and -1 for one that
turns round (roll, yaw). A joint of the trunk that has no side (the waist) is compared with itself in the mirrored
clip in the same way. The tool takes --sample pairs at random (default 1500, all when there are fewer) and, for every
joint that has a ``left_`` and a ``right_`` version and then for every other joint, prints

    sign        +1 or -1, whichever fits the data better
    left        the mean angle of the left joint in the original clips, in degrees
    bias        the mean over all frames of  sign * right(mirrored) - left(original)
    rms         the root mean square of that difference
    clips >10   the share of pairs whose own mean difference is beyond 10 degrees either way

A bias near zero with a small rms is a symmetric retarget. A bias of many degrees says that the two sides are solved
to different angles for the same pose: the binding of the robot to the source body, or the solve, is not symmetric,
and the policy trained on the data learns the offset. A large rms with no bias is scatter between two solves of the
same motion, which is what a redundant arm gives.

It needs numpy. Nothing is written.
"""
import argparse
import json
import multiprocessing
import os
import random
import sys
from pathlib import Path

import numpy as np

LEFT: list[int] = []
RIGHT: list[int] = []


def one(pair):
    """For a clip and its mirror: per joint pair the sums that give the mean and rms for both signs."""
    a, b = pair
    try:
        qa, qb = np.load(a)["qpos"], np.load(b)["qpos"]
    except Exception:
        return None
    n = min(len(qa), len(qb))
    if n < 2 or qa.ndim != 2 or qb.ndim != 2 or abs(len(qa) - len(qb)) > 2:
        return None
    left = np.degrees(qa[:n, LEFT].astype(np.float64))
    right = np.degrees(qb[:n, RIGHT].astype(np.float64))
    plus, minus = right - left, -right - left
    return (n, left.sum(axis=0), plus.sum(axis=0), (plus * plus).sum(axis=0), minus.sum(axis=0),
            (minus * minus).sum(axis=0), plus.mean(axis=0), minus.mean(axis=0))


def main() -> None:
    global LEFT, RIGHT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--sample", type=int, default=1500, help="pairs read")
    ap.add_argument("--suffix", default="_M", help="what the name of a mirrored clip ends in")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1))
    args = ap.parse_args()
    m = json.loads((args.dataset / "manifest.json").read_text())
    names = m["qpos_names"]
    joints = [n[len("left_"):] for n in names if n.startswith("left_") and "right_" + n[len("left_"):] in names]
    if not joints:
        raise SystemExit("no joint with a left_ and a right_ version in qpos_names of the manifest")
    LEFT = [names.index("left_" + j) for j in joints]
    RIGHT = [names.index("right_" + j) for j in joints]
    middle = [n for n in names[7:] if not n.startswith(("left_", "right_"))]
    joints += middle
    LEFT += [names.index(n) for n in middle]
    RIGHT += [names.index(n) for n in middle]
    motions = args.dataset / m.get("motions_subdir", "motions")
    print(f"scanning {motions}", file=sys.stderr, flush=True)
    files = {str(p) for p in motions.rglob("*.npz")}
    tail = args.suffix + ".npz"
    pairs = sorted((f, f[:-4] + tail) for f in files if not f.endswith(tail) and f[:-4] + tail in files)
    if not pairs:
        raise SystemExit(f"no clip has a copy that ends in {tail}")
    picked = pairs if len(pairs) <= args.sample else random.Random(args.seed).sample(pairs, args.sample)
    with multiprocessing.get_context("fork").Pool(args.workers) as pool:
        got = [r for r in pool.imap(one, picked, chunksize=16) if r is not None]
    if not got:
        raise SystemExit("no pair read")
    n = sum(g[0] for g in got)
    left = sum(g[1] for g in got) / n
    stats = {}
    for name, s_i, q_i, c_i in (("+1", 2, 3, 6), ("-1", 4, 5, 7)):
        bias = sum(g[s_i] for g in got) / n
        rms = np.sqrt(sum(g[q_i] for g in got) / n)
        per_clip = np.array([g[c_i] for g in got])
        stats[name] = (bias, rms, 100.0 * (np.abs(per_clip) > 10.0).mean(axis=0))
    print(f"{args.dataset.name}: {len(got)} pairs of {len(pairs)}, {n} frames; "
          "difference = sign * right joint of the mirrored clip - left joint of the original clip, in degrees")
    width = max(len(j) for j in joints)
    print(f"{'joint'.ljust(width)}  {'sign':>4}  {'left':>7}  {'bias':>7}  {'rms':>6}  {'clips >10':>9}")
    for k, joint in enumerate(joints):
        sign = "+1" if stats["+1"][1][k] <= stats["-1"][1][k] else "-1"
        bias, rms, far = stats[sign]
        print(f"{joint.ljust(width)}  {sign:>4}  {left[k]:7.1f}  {bias[k]:7.1f}  {rms[k]:6.1f}  {far[k]:7.1f} %")


if __name__ == "__main__":
    main()
