#!/usr/bin/env python3
"""Take clips out of an any4hdmi dataset on disk and keep its manifest and views true.

    drop_from_any4hdmi.py DATASET NAME... [--dry-run]

DATASET is a dataset directory (it holds manifest.json). NAME is a clip as the tools of this fork print it: a path
under the motions directory (``230125/turn_crouch_360_001__A148.npz``, with or without ``.npz``) or a stem
(``230125__turn_crouch_360_001__A148``). For each clip the file is deleted, its line is taken out of every
``views/*.txt``, and the manifest's ``num_motions`` and ``total_hours`` are lowered by what the clip held. A name
that matches no file stops the tool before anything is changed. It needs numpy. --dry-run only prints.

For a package of tools/package_mimiclite_g1.sh, write its summary again afterwards:
``python3 PKG/mimiclite_mixture.py PKG``.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("names", nargs="+")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    manifest_path = args.dataset / "manifest.json"
    m = json.loads(manifest_path.read_text())
    motions = args.dataset / m.get("motions_subdir", "motions")
    rels = []
    for name in args.names:
        rel = name.removeprefix("motions/").removesuffix(".npz")
        if "/" not in rel and "__" in rel:
            rel = rel.replace("__", "/", 1)
        rel += ".npz"
        if not (motions / rel).is_file():
            raise SystemExit(f"{name}: no file {motions / rel}; nothing was changed")
        rels.append(rel)
    rels = list(dict.fromkeys(rels))
    frames = sum(len(np.load(motions / rel)["qpos"]) for rel in rels)
    hours = frames * float(m["timestep"]) / 3600
    print(f"{args.dataset}: {len(rels)} clips, {frames} frames, {hours:.4f} hours to take out of "
          f"{m.get('num_motions')} clips, {m.get('total_hours')} hours")
    views = sorted((args.dataset / "views").glob("*.txt")) if (args.dataset / "views").is_dir() else []
    gone = set(rels) | {"motions/" + r for r in rels}
    for view in views:
        lines = view.read_text().splitlines()
        kept = [ln for ln in lines if ln.strip() not in gone]
        print(f"  views/{view.name}: {len(lines) - len(kept)} of {len(lines)} lines")
        if not args.dry_run and len(kept) != len(lines):
            view.write_text("".join(ln + "\n" for ln in kept))
    if args.dry_run:
        print("dry run: nothing was changed")
        return
    for rel in rels:
        (motions / rel).unlink()
    if "num_motions" in m:
        m["num_motions"] = int(m["num_motions"]) - len(rels)
    if "total_hours" in m:
        m["total_hours"] = float(m["total_hours"]) - hours
    manifest_path.write_text(json.dumps(m, indent=2) + "\n")
    left = sum(1 for _ in motions.rglob("*.npz"))
    print(f"now {m.get('num_motions')} clips in the manifest, {left} files, {m.get('total_hours'):.4f} hours")


if __name__ == "__main__":
    main()
