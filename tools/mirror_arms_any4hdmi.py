#!/usr/bin/env python3
"""Give both arms of a mirror-paired dataset the solve of one side.

    mirror_arms_any4hdmi.py SRC DEST [--side left] [--joints REGEX] [--suffix _M] [--workers N]

SRC is an any4hdmi dataset directory (it holds manifest.json) whose clips come in pairs: a clip and its mirrored copy,
the same name with --suffix before ``.npz`` (BONES-SEED: ``_M``). DEST is the dataset to write; SRC is not changed.

A retargeter whose binding is not mirror symmetric solves the two arms to different joint angles for the same pose
(tools/mirror_balance_any4hdmi.py measures it). The arm of one side of the mirrored clip is the same human arm as the
other side of the original, solved with the other side's binding. So, with --side left (the default), for every pair
A and A_M and every joint of the arm that --joints matches (default: shoulder, elbow and wrist joints):

    right joint of A    :=  sign * left joint of A_M
    right joint of A_M  :=  sign * left joint of A

with sign -1 for roll and yaw joints and +1 for the others (pitch, elbow). The left arms, the legs, the trunk and the
root stay as they are. After this both arms carry the left side's solve, and mirror_balance_any4hdmi.py reads a bias
of zero for the arm.

What it rests on, and what it does not check: the trunk of A_M is the mirror of the trunk of A (mirror_balance prints
the waist joints: their rms should be a few degrees at most), because the arm angles are relative to the trunk; the
robot's joint ranges are mirror symmetric; the transplanted arm was free of collisions in the mirrored solve and is
not tested again against the body of this clip.

A clip without a partner, or a pair whose lengths differ, is copied unchanged and counted; --drop-unpaired leaves
such clips out (and out of the views). The manifest, the views and every other file of SRC are copied; the manifest's
``num_motions`` and ``total_hours`` are set to what DEST holds. It needs numpy.
"""
import argparse
import json
import multiprocessing
import os
import re
import shutil
import sys
from pathlib import Path

import numpy as np

SRC: Path = Path()
DEST: Path = Path()
TAKE: list[int] = []
GIVE: list[int] = []
SIGN: np.ndarray = np.zeros(0)
SUFFIX = "_M"


def pair(rel: str):
    """Write a clip and its mirror with the arms exchanged; returns (clips written, frames, exchanged)."""
    a, b = SRC / rel, SRC / (rel[:-4] + SUFFIX + ".npz")
    qa, qb = np.load(a)["qpos"], np.load(b)["qpos"]
    out = 0
    if len(qa) == len(qb):
        na, nb = qa.copy(), qb.copy()
        na[:, GIVE] = SIGN * qb[:, TAKE]
        nb[:, GIVE] = SIGN * qa[:, TAKE]
        qa, qb, out = na, nb, 1
    for path, q in ((a, qa), (b, qb)):
        dest = DEST / path.relative_to(SRC)
        dest.parent.mkdir(parents=True, exist_ok=True)
        np.savez(dest, qpos=q.astype(np.float32))
    return 2, len(qa) + len(qb), out


def single(rel: str):
    dest = DEST / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(SRC / rel, dest)
    return 1, len(np.load(dest)["qpos"]), 0


def main() -> None:
    global SRC, DEST, TAKE, GIVE, SIGN, SUFFIX
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--side", choices=("left", "right"), default="left", help="the side whose solve both arms get")
    ap.add_argument("--joints", default="shoulder|elbow|wrist", help="regex: the joints of the arm")
    ap.add_argument("--suffix", default="_M")
    ap.add_argument("--drop-unpaired", action="store_true")
    ap.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1))
    args = ap.parse_args()
    if args.dest.exists() and any(args.dest.iterdir()):
        raise SystemExit(f"{args.dest} exists and is not empty")
    m = json.loads((args.src / "manifest.json").read_text())
    names = m["qpos_names"]
    other = "right" if args.side == "left" else "left"
    arm = [n[len(args.side) + 1:] for n in names
           if n.startswith(args.side + "_") and re.search(args.joints, n) and other + n[len(args.side):] in names]
    if not arm:
        raise SystemExit("no arm joint matches --joints on both sides")
    TAKE = [names.index(f"{args.side}_{j}") for j in arm]
    GIVE = [names.index(f"{other}_{j}") for j in arm]
    SIGN = np.array([-1.0 if re.search("roll|yaw", j) else 1.0 for j in arm], dtype=np.float32)
    SUFFIX = args.suffix
    print(f"{other} arm := sign * {args.side} arm of the mirrored clip, for: "
          + ", ".join(f"{j} ({'+' if s > 0 else '-'})" for j, s in zip(arm, SIGN)))
    motions_name = m.get("motions_subdir", "motions")
    SRC, DEST = args.src, args.dest
    print(f"scanning {args.src / motions_name}", file=sys.stderr, flush=True)
    rels = sorted(str(p.relative_to(args.src)) for p in (args.src / motions_name).rglob("*.npz"))
    have, tail = set(rels), args.suffix + ".npz"
    pairs = [r for r in rels if not r.endswith(tail) and r[:-4] + tail in have]
    paired = set(pairs) | {r[:-4] + tail for r in pairs}
    singles = [r for r in rels if r not in paired]
    args.dest.mkdir(parents=True, exist_ok=True)
    clips = frames = exchanged = 0
    with multiprocessing.get_context("fork").Pool(args.workers) as pool:
        for k, (c, f, x) in enumerate(pool.imap_unordered(pair, pairs, chunksize=32)):
            clips, frames, exchanged = clips + c, frames + f, exchanged + x
            if (k + 1) % 10000 == 0:
                print(f"  {k + 1}/{len(pairs)} pairs", file=sys.stderr, flush=True)
        if not args.drop_unpaired:
            for c, f, _ in pool.imap_unordered(single, singles, chunksize=32):
                clips, frames = clips + c, frames + f
    # everything else of SRC: the views and whatever else lies beside the motions
    prefix = motions_name + "/"
    gone = {r[len(prefix):] for r in singles} if args.drop_unpaired else set()
    for p in sorted(args.src.rglob("*")):
        rel = p.relative_to(args.src)
        if p.is_dir() or rel.parts[0] in (motions_name, ".cache") or rel.name == "manifest.json":
            continue
        dest = args.dest / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if rel.parts[0] == "views" and p.suffix == ".txt" and gone:
            lines = [ln for ln in p.read_text().splitlines() if ln.strip().removeprefix(prefix) not in gone]
            dest.write_text("".join(ln + "\n" for ln in lines))
        else:
            shutil.copyfile(p, dest)
    m["num_motions"] = clips
    if "total_hours" in m:
        m["total_hours"] = frames * float(m["timestep"]) / 3600
    (args.dest / "manifest.json").write_text(json.dumps(m, indent=2) + "\n")
    print(f"{args.dest}: {clips} clips, {frames} frames; {exchanged} pairs exchanged, "
          f"{len(pairs) - exchanged} pairs of different lengths copied unchanged, {len(singles)} clips without a "
          f"partner {'left out' if args.drop_unpaired else 'copied unchanged'}")


if __name__ == "__main__":
    main()
