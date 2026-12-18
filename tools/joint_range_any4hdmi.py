#!/usr/bin/env python3
"""How far does each joint go in any4hdmi motion datasets, and do frames pile up at an extreme?

    joint_range_any4hdmi.py PATH... [--joints REGEX] [--outside REGEX:LO:HI ...] [--mjcf XML] [--near DEG]
                            [--flag SHARE] [--workers N]

PATH is a dataset directory (it holds manifest.json) or a package of tools/package_mimiclite_g1.sh (it holds
datasets/): then every dataset in it is read, with PKG/g1_xmls/g1-mode_13_15.xml as the model unless --mjcf names
another. Every frame of every clip is read. It needs numpy; with mujoco and a model it also prints the joint ranges
of the model. Nothing is written.

A retargeter that solves on a model with narrowed joint limits leaves a mark in its output: the smallest (or largest)
angle of a joint is the narrowed limit to a fraction of a degree, and many frames sit right at it, because every
motion that asked for more was stopped there. Motion that never reached a limit thins out towards its extreme.

For each joint that --joints matches (default: hip pitch and shoulder yaw), one table with a row per dataset:

    min, max        the smallest and largest angle in degrees over all frames
    at min, at max  the share of all frames within --near degrees (default 0.5) of that extreme
    clips           the clips with a frame within --near degrees of the min / of the max

and after the tables, for all joints: every joint and side of a dataset where frames pile up at the extreme: at least
--flag of the frames (default 0.05 %) are within --near degrees of it, and at least three times as many as in the
next band of the same width. These are the candidates for a limit that the data was cut at. A joint that rests at its
extreme in the motions themselves (a straight knee) shows the same mark, so compare with the model's range and with
the other datasets. A joint that hardly moves in a dataset is left out.

--outside REGEX:LO:HI (may be given several times) asks how much of each dataset lies beyond an interval, for example
beyond the narrowed limits found above: for every joint that REGEX matches, the share of frames and the clips with
an angle below LO or above HI, by more than --near degrees so that frames cut at LO or HI are not counted. When no
more than 20 clips of a dataset are beyond a side, their names are printed.

    --outside "hip_pitch:-90:999" --outside "left_shoulder_yaw:-80.2:114.6" --outside "right_shoulder_yaw:-114.6:80.2"

Angles are binned to 0.25 degrees, so the shares are good to that resolution.
"""
import argparse
import json
import multiprocessing
import os
import re
import sys
from pathlib import Path

import numpy as np

BIN, SPAN = 0.25, 200.0                    # degrees: bin width, and the histogram reaches from -SPAN to SPAN
NB = int(2 * SPAN / BIN)


def datasets_of(path: Path) -> list[Path]:
    if (path / "manifest.json").is_file():
        return [path]
    found = sorted(p.parent for p in (path / "datasets").glob("*/manifest.json"))
    if not found:
        raise SystemExit(f"{path}: no manifest.json and no datasets/*/manifest.json")
    return found


def batch(args):
    """Histograms, extremes and per-clip extremes of a batch of clips."""
    files, nq = args
    hist = np.zeros((nq - 7, NB), dtype=np.int64)
    lo, hi = np.full(nq - 7, np.inf), np.full(nq - 7, -np.inf)
    clip_lo, clip_hi, frames, names = [], [], 0, []
    for f in files:
        try:
            q = np.degrees(np.load(f)["qpos"][:, 7:].astype(np.float64))
        except Exception:
            continue
        if q.ndim != 2 or q.shape[1] != nq - 7 or not len(q) or not np.isfinite(q).all():
            continue
        frames += len(q)
        names.append(f.parent.name + "/" + f.name)
        clip_lo.append(q.min(axis=0))
        clip_hi.append(q.max(axis=0))
        idx = np.clip(((q + SPAN) / BIN).astype(np.int64), 0, NB - 1)
        for j in range(nq - 7):
            hist[j] += np.bincount(idx[:, j], minlength=NB)
    if clip_lo:
        clip_lo, clip_hi = np.array(clip_lo), np.array(clip_hi)
        lo, hi = clip_lo.min(axis=0), clip_hi.max(axis=0)
    else:
        clip_lo = clip_hi = np.zeros((0, nq - 7))
    return hist, lo, hi, clip_lo, clip_hi, frames, names


def read(root: Path, workers: int) -> dict:
    m = json.loads((root / "manifest.json").read_text())
    files = sorted((root / m.get("motions_subdir", "motions")).rglob("*.npz"))
    nq = int(m["qpos_dim"])
    jobs = [(files[i:i + 400], nq) for i in range(0, len(files), 400)]
    hist = np.zeros((nq - 7, NB), dtype=np.int64)
    lo, hi = np.full(nq - 7, np.inf), np.full(nq - 7, -np.inf)
    clip_lo, clip_hi, frames, names = [], [], 0, []
    with multiprocessing.get_context("fork").Pool(min(workers, max(1, len(jobs)))) as pool:
        for k, (h, a, b, cl, ch, n, nm) in enumerate(pool.imap(batch, jobs)):
            names += nm
            hist += h
            lo, hi = np.minimum(lo, a), np.maximum(hi, b)
            clip_lo.append(cl)
            clip_hi.append(ch)
            frames += n
            if (k + 1) % 50 == 0:
                done = min((k + 1) * 400, len(files))
                print(f"  {root.name}: {done}/{len(files)} clips", file=sys.stderr, flush=True)
    return {"name": root.name, "joints": m["qpos_names"][7:], "hist": hist, "lo": lo, "hi": hi, "frames": frames,
            "clip_lo": np.concatenate(clip_lo), "clip_hi": np.concatenate(clip_hi), "names": names}


def model_ranges(mjcf: Path | None) -> dict[str, tuple[float, float]]:
    if mjcf is None or not mjcf.is_file():
        return {}
    try:
        import mujoco
    except ImportError:
        print("no mujoco: the joint ranges of the model are not printed", file=sys.stderr)
        return {}
    model = mujoco.MjModel.from_xml_path(str(mjcf))
    return {model.joint(j).name: tuple(np.degrees(model.jnt_range[j])) for j in range(model.njnt)
            if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and model.jnt_limited[j]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", type=Path, nargs="+")
    ap.add_argument("--joints", default="hip_pitch|shoulder_yaw", help="regex: the joints that get a table")
    ap.add_argument("--outside", action="append", default=[], metavar="REGEX:LO:HI",
                    help="count frames and clips below LO or above HI degrees for the joints REGEX matches")
    ap.add_argument("--mjcf", type=Path, help="the model of the datasets, for its joint ranges")
    ap.add_argument("--near", type=float, default=0.5, help="degrees from an extreme that count as at it")
    ap.add_argument("--flag", type=float, default=0.05, help="percent of frames at an extreme that is listed")
    ap.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1))
    args = ap.parse_args()
    mjcf = args.mjcf
    if mjcf is None:
        for p in args.paths:
            if (p / "g1_xmls" / "g1-mode_13_15.xml").is_file():
                mjcf = p / "g1_xmls" / "g1-mode_13_15.xml"
    ranges = model_ranges(mjcf)
    sets = []
    for path in args.paths:
        for root in datasets_of(path):
            print(f"reading {root.name}", file=sys.stderr, flush=True)
            d = read(root, args.workers)
            if d["frames"]:
                sets.append(d)
    if not sets:
        raise SystemExit("no clip read")
    nb = max(1, round(args.near / BIN))

    def share(d, j, side):
        """Percent of frames within --near of the extreme, and the clips that reach it."""
        ext = d["lo"][j] if side == "min" else d["hi"][j]
        k = int(np.clip((ext + SPAN) / BIN, 0, NB - 1))
        s = d["hist"][j, k:k + nb].sum() if side == "min" else d["hist"][j, max(0, k - nb + 1):k + 1].sum()
        clips = int((d["clip_lo"][:, j] <= ext + args.near).sum() if side == "min"
                    else (d["clip_hi"][:, j] >= ext - args.near).sum())
        nxt = (d["hist"][j, k + nb:k + 2 * nb].sum() if side == "min"
               else d["hist"][j, max(0, k - 2 * nb + 1):max(0, k - nb + 1)].sum())
        return 100.0 * s / d["frames"], clips, s / max(nxt, 1)

    print(f"model: {mjcf if ranges else 'none'}; at an extreme: within {args.near:g} deg; angles in degrees")
    width = max(len(d["name"]) for d in sets)
    for joint in [j for j in sets[0]["joints"] if re.search(args.joints, j)]:
        rng = ranges.get(joint)
        print(f"\n{joint}" + (f"   range of the model {rng[0]:.1f} to {rng[1]:.1f}" if rng else ""))
        print(f"{'dataset'.ljust(width)}  {'min':>8}  {'at min':>9}  {'clips':>6}  {'max':>8}  {'at max':>9}  "
              f"{'clips':>6}")
        for d in sets:
            if joint not in d["joints"]:
                continue
            j = d["joints"].index(joint)
            (a, ca, _), (b, cb, _) = share(d, j, "min"), share(d, j, "max")
            print(f"{d['name'].ljust(width)}  {d['lo'][j]:8.1f}  {a:7.3f} %  {ca:6d}  {d['hi'][j]:8.1f}  {b:7.3f} %  "
                  f"{cb:6d}")
    for spec in args.outside:
        pattern, lo_s, hi_s = spec.rsplit(":", 2)
        lo_deg, hi_deg = float(lo_s), float(hi_s)
        for joint in [j for j in sets[0]["joints"] if re.search(pattern, j)]:
            print(f"\n{joint}   beyond {lo_deg:g} to {hi_deg:g} by more than {args.near:g} deg")
            print(f"{'dataset'.ljust(width)}  {'below':>9}  {'clips':>6}  {'above':>9}  {'clips':>6}")
            listed = []
            for d in sets:
                if joint not in d["joints"]:
                    continue
                j = d["joints"].index(joint)
                k_lo = int(np.clip(np.floor((lo_deg - args.near + SPAN) / BIN), 0, NB))
                k_hi = int(np.clip(np.ceil((hi_deg + args.near + SPAN) / BIN), 0, NB))
                below, above = d["hist"][j, :k_lo].sum(), d["hist"][j, k_hi:].sum()
                c_lo = np.flatnonzero(d["clip_lo"][:, j] < lo_deg - args.near)
                c_hi = np.flatnonzero(d["clip_hi"][:, j] > hi_deg + args.near)
                print(f"{d['name'].ljust(width)}  {100.0 * below / d['frames']:7.3f} %  {len(c_lo):6d}  "
                      f"{100.0 * above / d['frames']:7.3f} %  {len(c_hi):6d}")
                for side, c, ext in (("below", c_lo, d["clip_lo"]), ("above", c_hi, d["clip_hi"])):
                    if 0 < len(c) <= 20:
                        listed += [f"  {d['name']} {side}: {d['names'][i]} ({ext[i, j]:.1f})" for i in c]
            if listed:
                print("\n".join(listed))
    print(f"\nall joints: extremes where frames pile up (at least {args.flag:g} % of the frames, and at least 3 times "
          "the next band)")
    for d in sets:
        found = []
        for j, joint in enumerate(d["joints"]):
            for side in ("min", "max"):
                s, clips, ratio = share(d, j, side)
                if s >= args.flag and ratio >= 3 and d["hi"][j] - d["lo"][j] >= 4 * args.near:
                    ext = d["lo"][j] if side == "min" else d["hi"][j]
                    rng = ranges.get(joint)
                    lim = "" if rng is None else f", model {rng[0 if side == 'min' else 1]:.1f}"
                    found.append(f"  {joint} {side} {ext:.1f}{lim}: {s:.3f} % of the frames, {ratio:.0f} times the "
                                 f"next band, {clips} clips")
        print(f"{d['name']} ({d['frames']} frames, {len(d['clip_lo'])} clips):" + ("" if found else " none"))
        if found:
            print("\n".join(found))


if __name__ == "__main__":
    main()
