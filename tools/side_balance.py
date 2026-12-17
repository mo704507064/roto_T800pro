#!/usr/bin/env python3
"""Compare the left and the right joints of a ``roto run`` over clips and their mirrored copies.

    side_balance.py OUT STEMS [--sample N] [--workers N]

OUT is the directory of ``roto run`` and STEMS a stem list that holds mirrored copies (keys that end in ``_M``).
The tool takes N original clips (default 3000), evenly spaced in the list, whose mirrored copy is in the list too,
and reads both of each pair. Over such pairs the source is mirror symmetric, so a left joint and its right
counterpart should see the same angles up to their sign; a difference comes from the binding or the solve.

Per joint pair it prints, in degrees over all frames, the mean and the mean absolute angle of the left and of the
right joint, and the left mean absolute angle less the right one.
"""
import argparse
import multiprocessing
import os
import re
from pathlib import Path

import numpy as np

OUT: Path = Path()


def read(stem: str) -> tuple[np.ndarray, np.ndarray, int, list[str]] | None:
    date, key = stem.split("__", 1)
    npz = OUT / date / f"{key}.npz"
    if not npz.is_file():
        return None
    clip = np.load(npz)
    q = clip["qpos"][:, 7:].astype(np.float64)
    return q.sum(axis=0), np.abs(q).sum(axis=0), len(q), [str(n) for n in clip["joint_names"][1:]]


def side_key(name: str, word: str, letter: str) -> str | None:
    """The joint name without its side (``left_hip_pitch_joint``, ``J01_HIP_ROLL_L``) and index; None for a joint of
    another side or of none."""
    m = re.fullmatch(rf"(?:J\d+_)?(.+)_{letter}", name) or re.fullmatch(rf"{word}_(.+?)(?:_joint)?", name)
    return m.group(1) if m else None


def main() -> None:
    global OUT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("stems", type=Path)
    ap.add_argument("--sample", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1))
    args = ap.parse_args()
    OUT = args.out
    stems = [ln.strip() for ln in args.stems.read_text().splitlines() if ln.strip()]
    have = set(stems)
    originals = [s for s in stems if not s.endswith("_M") and s + "_M" in have]
    step = max(1, len(originals) // max(1, args.sample))
    picked = originals[::step][:args.sample]
    jobs = [s for o in picked for s in (o, o + "_M")]
    with multiprocessing.get_context("fork").Pool(args.workers) as pool:
        results = [r for r in pool.imap(read, jobs, chunksize=32) if r is not None]
    if not results:
        raise SystemExit("no clip read")
    names = results[0][3]
    total = np.sum([r[0] for r in results], axis=0)
    total_abs = np.sum([r[1] for r in results], axis=0)
    frames = sum(r[2] for r in results)
    print(f"{len(picked)} pairs of {len(originals)} in the list, {len(results)} clips read, {frames} frames")
    print(f"{'joint':16s} {'mean L':>8s} {'mean R':>8s} {'|L|':>8s} {'|R|':>8s} {'|L|-|R|':>8s}   degrees")
    index = {n: i for i, n in enumerate(names)}
    for left in names:
        key = side_key(left, "left", "L")
        right = next((n for n in names if key and n != left and side_key(n, "right", "R") == key), None)
        if right is None:
            continue
        i, j = index[left], index[right]
        v = np.rad2deg([total[i], total[j], total_abs[i], total_abs[j]]) / frames
        print(f"{key:16s} {v[0]:8.2f} {v[1]:8.2f} {v[2]:8.2f} {v[3]:8.2f} {v[2] - v[3]:8.2f}")


if __name__ == "__main__":
    main()
