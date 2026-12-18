#!/usr/bin/env python3
"""Write clips of a ``roto run`` as an any4hdmi dataset, the motion format MimicLite trains on.

    to_any4hdmi.py SRC DEST STEMS --name NAME --mjcf REF [--robot ROBOT] [--target-mjcf FILE] [--workers N]

SRC is a directory of roto clips (``<date>/<key>.npz``; take the lowered clips of ground_clips.py), STEMS the list
of the clips to write, DEST the dataset root. The layout is that of any4hdmi format version 2
(github.com/EGalahad/any4hdmi, docs/dataset_format.md):

    DEST/manifest.json
    DEST/motions/<date>/<key>.npz      one array, ``qpos`` float32 (frames, nq), MuJoCo order, root quaternion w x y z

NAME is the ``dataset_name`` of the manifest. REF is its ``mjcf``: the model the trainer loads for these motions,
either a Hugging Face reference (``hf://elijahgalahad/g1_xmls@main/g1-mode_13_15.xml``, the G1 of any4hdmi) or the
path of a local MJCF, which is written relative to DEST. ROBOT (default unitree_g1) is the roto robot the clips were
solved on; its joints, in MuJoCo order, give ``qpos_names`` by the rule of any4hdmi (the root as ``root_tx`` to
``root_qz``, a hinge by its joint name). The ``timestep`` is that of the clips (1/30 s).

roto solved the clips on its own model of the robot. --target-mjcf FILE, a local copy of the model of REF, checks
that the two agree before anything is written: the same joints in the same order, and the fraction of the frames
of each joint that lie outside the joint range of FILE, with the largest excess. The tool stops when the joints
differ; it reports range excesses and writes the clips as they are.
"""
import argparse
import json
import multiprocessing
import os
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

import roto

CTX: dict = {}


def qpos_names(model: mujoco.MjModel) -> list[str]:
    """The names of the qpos entries by the rule of any4hdmi (utils/mjcf.py, qpos_names_from_model)."""
    names: list[str] = []
    for j in range(model.njnt):
        name, kind = model.joint(j).name, int(model.jnt_type[j])
        if kind == int(mujoco.mjtJoint.mjJNT_FREE):
            stem = "root" if not names else name
            names += [f"{stem}_{c}" for c in ("tx", "ty", "tz", "qw", "qx", "qy", "qz")]
        elif kind in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
            names.append(name)
        else:
            raise SystemExit(f"joint {name}: a type any4hdmi's rule and this tool do not write")
    return names


def hinge_names(model: mujoco.MjModel) -> list[str]:
    hinge = int(mujoco.mjtJoint.mjJNT_HINGE)
    return [model.joint(j).name for j in range(model.njnt) if int(model.jnt_type[j]) == hinge]


def convert(stem: str) -> tuple[int, np.ndarray, np.ndarray] | None:
    """(frames, frames outside the target range per hinge, largest excess per hinge) of one clip, written."""
    date, key = stem.split("__", 1)
    src = CTX["src"] / date / f"{key}.npz"
    if not src.is_file():
        return None
    q = np.load(src)["qpos"].astype(np.float32)
    hinges = q[:, 7:]
    lo, hi = CTX["lo"], CTX["hi"]
    excess = np.maximum(lo - hinges, hinges - hi).clip(min=0.0) if lo is not None else np.zeros_like(hinges)
    dst = CTX["dest"] / "motions" / date / f"{key}.npz"
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, qpos=q)
    tmp.replace(dst)
    return len(q), (excess > 1e-6).sum(axis=0), excess.max(axis=0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument("stems", type=Path)
    ap.add_argument("--name", required=True, help="the dataset_name of the manifest")
    ap.add_argument("--mjcf", required=True, help="hf://REPO@REV/PATH or a local MJCF: the model of the manifest")
    ap.add_argument("--robot", default="unitree_g1")
    ap.add_argument("--target-mjcf", type=Path, help="a local copy of the model of --mjcf, to check against")
    ap.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1))
    args = ap.parse_args()
    robot = roto.load_robot(args.robot)
    model = mujoco.MjModel.from_xml_path(str(robot.model_path))
    names, joints = qpos_names(model), hinge_names(model)
    lo = hi = None
    if args.target_mjcf is not None:
        target = mujoco.MjModel.from_xml_path(str(args.target_mjcf))
        theirs = hinge_names(target)
        if qpos_names(target) != names:
            only_ours = [n for n in joints if n not in theirs]
            only_theirs = [n for n in theirs if n not in joints]
            raise SystemExit(f"the joints differ: nq {model.nq} here, {target.nq} in {args.target_mjcf}; only here "
                             f"{only_ours}; only there {only_theirs}; same names in another order "
                             f"{not only_ours and not only_theirs}")
        ids = [target.joint(n).id for n in joints]
        limited = target.jnt_limited[ids].astype(bool)
        lo = np.where(limited, target.jnt_range[ids, 0], -np.inf)
        hi = np.where(limited, target.jnt_range[ids, 1], np.inf)
        ours = np.array([model.jnt_range[model.joint(n).id] for n in joints])
        narrower = [(n, ours[i], (lo[i], hi[i])) for i, n in enumerate(joints)
                    if lo[i] > ours[i, 0] + 1e-4 or hi[i] < ours[i, 1] - 1e-4]
        print(f"{args.target_mjcf.name}: the same {len(joints)} joints in the same order; "
              f"{len(narrower)} joints have a narrower range there")
        for n, a, b in narrower:
            print(f"  {n}: {a[0]:.3f} to {a[1]:.3f} here, {b[0]:.3f} to {b[1]:.3f} there")
    stems = [ln.strip() for ln in args.stems.read_text().splitlines() if ln.strip()]
    args.dest.mkdir(parents=True, exist_ok=True)
    CTX.update(src=args.src, dest=args.dest, lo=lo, hi=hi)
    frames, clips = 0, 0
    outside, worst = np.zeros(len(joints), dtype=int), np.zeros(len(joints))
    t0 = time.monotonic()
    with multiprocessing.get_context("fork").Pool(args.workers) as pool:
        for i, res in enumerate(pool.imap(convert, stems, chunksize=64)):
            if res is not None:
                clips += 1
                frames += res[0]
                outside += res[1]
                worst = np.maximum(worst, res[2])
            if (i + 1) % 10000 == 0 or i + 1 == len(stems):
                print(f"wrote {i + 1}/{len(stems)} clips, {time.monotonic() - t0:.0f} s", file=sys.stderr, flush=True)
    if not clips:
        raise SystemExit("no clip read")
    fps = float(np.load(args.src / stems[0].split("__", 1)[0] / f"{stems[0].split('__', 1)[1]}.npz")["fps"])
    mjcf = args.mjcf
    if not mjcf.startswith("hf://"):
        mjcf = os.path.relpath(Path(mjcf).resolve(), args.dest.resolve())
    manifest = {
        "format_version": 2,
        "dataset_name": args.name,
        "mjcf": mjcf,
        "motions_subdir": "motions",
        "timestep": 1.0 / fps,
        "qpos_dim": len(names),
        "qpos_names": names,
        "num_motions": clips,
        "source": {"retargeter": "roto", "robot": str(args.robot), "clips": str(args.src), "stems": str(args.stems),
                   "fps": fps, "root_representation": "xyz + quaternion wxyz"},
        "total_hours": frames / fps / 3600.0,
    }
    (args.dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"{args.dest}: {clips} clips of {len(stems)} stems, {frames} frames, {frames / fps / 3600.0:.1f} hours at "
          f"{fps:g} fps")
    if lo is not None:
        over = [(n, outside[i] / frames, worst[i]) for i, n in enumerate(joints) if outside[i]]
        print(f"frames outside the joint ranges of {args.target_mjcf.name}: {len(over)} joints")
        for n, frac, w in sorted(over, key=lambda x: -x[1]):
            print(f"  {n}: {100 * frac:.3f} % of the frames, largest excess {w:.4f} rad")


if __name__ == "__main__":
    main()
