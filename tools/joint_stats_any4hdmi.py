#!/usr/bin/env python3
"""Compare how the joints move in any4hdmi motion datasets: where they sit, how fast they go, how much they jitter.

    joint_stats_any4hdmi.py PATH... [--joints REGEX] [--sample N] [--fps F] [--mjcf XML] [--seed S] [--workers N]

PATH is a dataset directory (it holds manifest.json) or a package of tools/package_mimiclite_g1.sh (it holds
datasets/): then every dataset in it is read. From each dataset --sample clips are drawn at random (default 2000,
all when it has fewer). It needs numpy; with mujoco and a model (--mjcf, or PKG/g1_xmls/g1-mode_13_15.xml of a
package) it also counts the frames at a joint limit. Nothing is written.

Two retargeters give the same human pose different joint angles where the robot has more joints than the pose
fixes: the twist of the arm can sit in the shoulder yaw or in the wrist roll. A policy trained on the references of
one and driven by those of the other sees joint angles from another distribution. This tool shows that difference
without paired clips, per joint and dataset, after every clip is resampled to --fps (default 30) so that datasets
of different rates compare:

    mean, std   of the angle over all sampled frames, in degrees
    p1, p99     the 1st and 99th percentile of the angle
    speed       the mean absolute joint velocity, in degrees per second
    jitter      the root mean square of the angle less its 5-frame moving average, in degrees: what is left when
                the motion itself is smoothed away. Motion capture solved over the whole clip is smooth; a solve
                frame by frame, or a noisy source, is not
    at limit    with a model: the share of frames within 2 degrees of a joint limit of the model

Read a table down its rows: datasets made by the same retargeter agree in mean and std for a joint whatever the
motions are, roughly; a dataset that sits elsewhere (another mean), uses more of the range (p1, p99), or jitters
more was solved differently. The motions of the datasets differ too, so small differences mean nothing.
"""
import argparse
import json
import multiprocessing
import os
import random
import re
import sys
from pathlib import Path

import numpy as np

FPS = 30.0
NQ = 0
COLS: list[int] = []
LIMITS: np.ndarray | None = None


def datasets_of(path: Path) -> list[Path]:
    if (path / "manifest.json").is_file():
        return [path]
    found = sorted(p.parent for p in (path / "datasets").glob("*/manifest.json"))
    if not found:
        raise SystemExit(f"{path}: no manifest.json and no datasets/*/manifest.json")
    return found


def one(args):
    """Per joint of a clip: sum, sum of squares, sum of |velocity|, sum of squared residual, frames at a limit; and
    a thinned copy of the angles for the percentiles."""
    path, dt = args
    try:
        q = np.load(path)["qpos"]
    except Exception:
        return None
    if q.ndim != 2 or q.shape[1] != NQ or len(q) < 8 or not np.isfinite(q).all():
        return None
    q = np.degrees(q[:, COLS].astype(np.float64))
    t = np.arange(len(q)) * dt
    grid = np.arange(0.0, t[-1] + 1e-9, 1.0 / FPS)
    if abs(dt - 1.0 / FPS) > 1e-6:
        q = np.stack([np.interp(grid, t, q[:, j]) for j in range(q.shape[1])], axis=1)
    if len(q) < 8:
        return None
    vel = np.abs(np.diff(q, axis=0)) * FPS
    kernel = np.ones(5) / 5
    smooth = np.stack([np.convolve(q[:, j], kernel, mode="valid") for j in range(q.shape[1])], axis=1)
    resid = q[2:-2] - smooth
    at = np.zeros(q.shape[1])
    if LIMITS is not None:
        at = ((q < LIMITS[:, 0] + 2.0) | (q > LIMITS[:, 1] - 2.0)).sum(axis=0).astype(np.float64)
    return (len(q), q.sum(axis=0), (q * q).sum(axis=0), len(vel), vel.sum(axis=0), len(resid),
            (resid * resid).sum(axis=0), at, q[::10])


def main() -> None:
    global FPS, NQ, COLS, LIMITS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", type=Path, nargs="+")
    ap.add_argument("--joints", default="wrist|shoulder_yaw|elbow", help="regex: the joints that get a table")
    ap.add_argument("--sample", type=int, default=2000, help="clips read per dataset")
    ap.add_argument("--fps", type=float, default=30.0, help="the rate every clip is resampled to")
    ap.add_argument("--mjcf", type=Path, help="the model of the datasets, for its joint limits")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1))
    args = ap.parse_args()
    FPS = args.fps
    mjcf = args.mjcf
    if mjcf is None:
        for p in args.paths:
            if (p / "g1_xmls" / "g1-mode_13_15.xml").is_file():
                mjcf = p / "g1_xmls" / "g1-mode_13_15.xml"
    ranges = {}
    if mjcf is not None and mjcf.is_file():
        try:
            import mujoco
            model = mujoco.MjModel.from_xml_path(str(mjcf))
            ranges = {model.joint(j).name: np.degrees(model.jnt_range[j]) for j in range(model.njnt)
                      if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and model.jnt_limited[j]}
        except ImportError:
            print("no mujoco: frames at a joint limit are not counted", file=sys.stderr)
    rng = random.Random(args.seed)
    results, joints = [], None
    for path in args.paths:
        for root in datasets_of(path):
            m = json.loads((root / "manifest.json").read_text())
            names = m["qpos_names"][7:]
            picked_joints = [n for n in names if re.search(args.joints, n)]
            if joints is None:
                joints = picked_joints
            if picked_joints != joints:
                print(f"{root.name}: other joints than the first dataset, left out", file=sys.stderr)
                continue
            NQ = int(m["qpos_dim"])
            COLS = [7 + names.index(n) for n in joints]
            LIMITS = np.array([ranges[n] for n in joints]) if all(n in ranges for n in joints) and joints else None
            files = sorted((root / m.get("motions_subdir", "motions")).rglob("*.npz"))
            picked = files if len(files) <= args.sample else rng.sample(files, args.sample)
            print(f"reading {root.name}: {len(picked)} of {len(files)} clips", file=sys.stderr, flush=True)
            dt = float(m["timestep"])
            with multiprocessing.get_context("fork").Pool(args.workers) as pool:
                got = [r for r in pool.imap(one, [(f, dt) for f in picked], chunksize=16) if r is not None]
            if not got:
                continue
            n = sum(g[0] for g in got)
            mean = sum(g[1] for g in got) / n
            std = np.sqrt(np.maximum(sum(g[2] for g in got) / n - mean * mean, 0.0))
            speed = sum(g[4] for g in got) / sum(g[3] for g in got)
            jitter = np.sqrt(sum(g[6] for g in got) / sum(g[5] for g in got))
            at = 100.0 * sum(g[7] for g in got) / n
            thin = np.concatenate([g[8] for g in got])
            p1, p99 = np.percentile(thin, 1, axis=0), np.percentile(thin, 99, axis=0)
            results.append((root.name, len(got), n, mean, std, p1, p99, speed, jitter, at, LIMITS is not None))
    if not results or not joints:
        raise SystemExit("no clip read, or no joint matches --joints")
    print(f"model: {mjcf if ranges else 'none'}; every clip resampled to {FPS:g} fps; angles in degrees")
    width = max(len(r[0]) for r in results)
    for j, joint in enumerate(joints):
        rng_txt = f"   range of the model {ranges[joint][0]:.1f} to {ranges[joint][1]:.1f}" if joint in ranges else ""
        print(f"\n{joint}{rng_txt}")
        print(f"{'dataset'.ljust(width)}  {'clips':>6}  {'mean':>7}  {'std':>6}  {'p1':>7}  {'p99':>7}  {'speed':>7}  "
              f"{'jitter':>6}  {'at limit':>9}")
        for name, clips, _, mean, std, p1, p99, speed, jitter, at, has in results:
            lim = f"{at[j]:7.2f} %" if has else ""
            print(f"{name.ljust(width)}  {clips:6d}  {mean[j]:7.1f}  {std[j]:6.1f}  {p1[j]:7.1f}  {p99[j]:7.1f}  "
                  f"{speed[j]:7.1f}  {jitter[j]:6.2f}  {lim:>9}")
    print("\nall these joints together, per dataset: mean speed in deg/s, jitter in deg")
    for name, clips, n, _, _, _, _, speed, jitter, _, _ in results:
        print(f"{name.ljust(width)}  {clips:6d} clips  {n:9d} frames  speed {speed.mean():6.1f}  "
              f"jitter {np.sqrt((jitter ** 2).mean()):5.2f}")


if __name__ == "__main__":
    main()
