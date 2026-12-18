#!/usr/bin/env python3
"""Check any4hdmi motion datasets on disk, without the trainer: are the files there, and do the clips look sane?

    check_any4hdmi.py PATH... [--mjcf XML] [--sample N] [--seed S]

PATH is a dataset directory (it holds manifest.json) or a package of tools/package_mimiclite_g1.sh (it holds
datasets/): then every dataset in it is checked, with PKG/g1_xmls/g1-mode_13_15.xml as the model unless --mjcf names
another. It needs numpy; with mujoco and a model it also checks joint ranges and heights. Nothing is written and no
policy is trained.

For each dataset, from the manifest and all files:

    clips     num_motions of the manifest, and the .npz files under its motions directory
    fps       1 / timestep
    names     whether qpos_names are those of the first dataset checked
    views     for every views/*.txt, the lines that name no file

and from --sample clips drawn at random (default 300, all when the dataset has fewer):

    bad       clips whose qpos is not (frames, qpos_dim) float32, or holds a value that is not finite
    quat      the largest | |quaternion| - 1 | of the root
    root_z    the root height in metres: median of the clips' medians, and the lowest and highest value
    speed     the root's horizontal speed in m/s: the largest of the clips' 99th percentiles
    out       with a model: the share of frames with a joint more than 0.001 rad outside its range
    low       with a model: the height of the lowest body origin, median over a clip's frames, then median over clips
              (for a robot that stands, the height of its ankle or foot origin above the ground)
    hours     the duration of the sampled clips, scaled to the whole dataset

The datasets of one robot can be compared line by line: a dataset whose root_z, low or speed is far from the others'
is in other units, another frame, or another model.
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np


def datasets_of(path: Path) -> list[Path]:
    if (path / "manifest.json").is_file():
        return [path]
    found = sorted(p.parent for p in (path / "datasets").glob("*/manifest.json"))
    if not found:
        raise SystemExit(f"{path}: no manifest.json and no datasets/*/manifest.json")
    return found


def load_model(mjcf: Path | None):
    if mjcf is None or not mjcf.is_file():
        return None
    try:
        import mujoco
    except ImportError:
        print("no mujoco: joint ranges and heights are not checked", file=sys.stderr)
        return None
    model = mujoco.MjModel.from_xml_path(str(mjcf))
    hinge = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and model.jnt_limited[j]]
    return mujoco, model, mujoco.MjData(model), np.array([model.jnt_qposadr[j] for j in hinge]), model.jnt_range[hinge]


def check(root: Path, first_names: list[str] | None, ctx, sample: int, rng: random.Random) -> tuple[dict, list[str]]:
    m = json.loads((root / "manifest.json").read_text())
    motions = root / m.get("motions_subdir", "motions")
    files = sorted(motions.rglob("*.npz"))
    dt, nq = float(m["timestep"]), int(m["qpos_dim"])
    row = {"dataset": root.name, "clips": f"{m.get('num_motions', '?')}/{len(files)}", "fps": f"{1 / dt:g}",
           "names": "first" if first_names is None else ("same" if m["qpos_names"] == first_names else "DIFFER")}
    notes = []
    if m.get("num_motions") != len(files):
        notes.append(f"the manifest says {m.get('num_motions')} clips, {len(files)} files are there")
    for view in sorted((root / "views").glob("*.txt")) if (root / "views").is_dir() else []:
        lines = [ln.strip() for ln in view.read_text().splitlines() if ln.strip()]
        gone = [ln for ln in lines if not (motions / ln.removeprefix("motions/")).is_file()]
        notes.append(f"views/{view.name}: {len(lines)} lines, {len(gone)} name no file"
                     + (f", first {gone[0]}" if gone else ""))
    picked = files if len(files) <= sample else rng.sample(files, sample)
    bad, quat, frames, zmed, zlo, zhi, speed, out, low = 0, 0.0, 0, [], np.inf, -np.inf, 0.0, 0, []
    for f in picked:
        try:
            q = np.load(f)["qpos"]
        except Exception as e:
            bad += 1
            notes.append(f"{f.relative_to(motions)}: {type(e).__name__}: {e}")
            continue
        if q.ndim != 2 or q.shape[1] != nq or q.dtype != np.float32 or not len(q) or not np.isfinite(q).all():
            bad += 1
            notes.append(f"{f.relative_to(motions)}: shape {q.shape}, {q.dtype}, finite {bool(np.isfinite(q).all())}")
            continue
        q = q.astype(np.float64)
        frames += len(q)
        quat = max(quat, float(np.abs(np.linalg.norm(q[:, 3:7], axis=1) - 1).max()))
        zmed.append(float(np.median(q[:, 2])))
        zlo, zhi = min(zlo, float(q[:, 2].min())), max(zhi, float(q[:, 2].max()))
        if len(q) > 1:
            speed = max(speed, float(np.percentile(np.linalg.norm(np.diff(q[:, :2], axis=0), axis=1) / dt, 99)))
        if ctx is not None and nq == ctx[1].nq:
            mujoco, model, data, adr, rng_j = ctx
            j = q[:, adr]
            out += int(((j < rng_j[:, 0] - 1e-3) | (j > rng_j[:, 1] + 1e-3)).any(axis=1).sum())
            lows = []
            for i in range(0, len(q), max(1, len(q) // 40)):
                data.qpos[:] = q[i]
                mujoco.mj_kinematics(model, data)
                lows.append(data.xpos[1:, 2].min())
            low.append(float(np.median(lows)))
    done = len(picked) - bad
    row |= {"sampled": str(len(picked)), "bad": str(bad), "quat": f"{quat:.1e}",
            "root_z": f"{np.median(zmed):.2f} ({zlo:.2f} to {zhi:.2f})" if zmed else "",
            "speed": f"{speed:.1f}", "out": f"{100 * out / frames:.3f} %" if low and frames else "",
            "low": f"{np.median(low):.3f}" if low else "",
            "hours": f"{frames * dt / 3600 * len(files) / done:.1f}" if done else ""}
    if ctx is not None and nq != ctx[1].nq:
        notes.append(f"qpos_dim {nq}, the model has {ctx[1].nq}: joint ranges and heights not checked")
    return row | {"_names": m["qpos_names"]}, notes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", type=Path, nargs="+")
    ap.add_argument("--mjcf", type=Path, help="the model of the datasets, for joint ranges and heights")
    ap.add_argument("--sample", type=int, default=300, help="clips read per dataset")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    mjcf = args.mjcf
    if mjcf is None:
        for p in args.paths:
            if (p / "g1_xmls" / "g1-mode_13_15.xml").is_file():
                mjcf = p / "g1_xmls" / "g1-mode_13_15.xml"
    ctx = load_model(mjcf)
    print(f"model: {mjcf if ctx is not None else 'none'}" + (f", nq {ctx[1].nq}" if ctx is not None else ""))
    rng, rows, first = random.Random(args.seed), [], None
    for path in args.paths:
        for root in datasets_of(path):
            print(f"reading {root.name}", file=sys.stderr, flush=True)
            row, notes = check(root, first, ctx, args.sample, rng)
            first = first or row.pop("_names")
            row.pop("_names", None)
            rows.append((row, notes))
    cols = ["dataset", "clips", "fps", "names", "sampled", "bad", "quat", "root_z", "speed", "out", "low", "hours"]
    width = {c: max(len(c), *(len(r[c]) for r, _ in rows)) for c in cols}
    print("  ".join(c.ljust(width[c]) for c in cols))
    for r, _ in rows:
        print("  ".join(r[c].ljust(width[c]) for c in cols))
    for r, notes in rows:
        for n in notes[:8]:
            print(f"{r['dataset']}: {n}")
        if len(notes) > 8:
            print(f"{r['dataset']}: and {len(notes) - 8} more")


if __name__ == "__main__":
    main()
