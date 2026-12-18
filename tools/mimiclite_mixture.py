#!/usr/bin/env python3
"""Finish a package of G1 training data for MimicLite in which roto's BONES-SEED clips replace the `sonic` dataset.

    mimiclite_mixture.py PKG [--contact CSV] [--single-frac F] [--single-s S]

PKG is the package directory that tools/package_mimiclite_g1.sh fills:

    PKG/datasets/roto_bones_seed/   the any4hdmi dataset of to_any4hdmi.py
    PKG/datasets/<name>/            the public G1 datasets of MimicLite's mixture, from Hugging Face

MimicLite's G1 mixture (mimic-lite, cfg/task/motion/g1/mixture.yaml) takes BONES-SEED twice: the whole `sonic`
dataset with a weight of 0.3 and its view `views/strict_one_leg.txt` with a weight of 0.1. The dataset and the tool
that wrote that view are not public, so this tool writes its own view of the roto dataset from CSV, the table of
contact_check.py: the clips in which exactly one foot is down in at least --single-frac of the frames that have a
foot down (default 0.9) and for a run of at least --single-s seconds (default 1.0). It is a stand-in with the same
purpose, balance on one leg, and not the same clip list. Without --contact the view that is already in PKG is kept:
that is the call after PKG has been moved, to another directory or another machine, because mixture_roto.yaml holds
absolute paths. The tool needs Python alone, and package_mimiclite_g1.sh puts a copy of it in PKG:

    python3 PKG/mimiclite_mixture.py PKG

It writes

    PKG/datasets/roto_bones_seed/views/strict_one_leg.txt   one `<date>/<key>.npz` per line
    PKG/mixture_roto.yaml   the motion configuration: mixture.yaml with local paths and the roto dataset
    PKG/PACKAGE.md          the datasets with their weights, clips, hours and what is missing

and prints PACKAGE.md. Copy mixture_roto.yaml to projects/mimic-lite/cfg/task/motion/g1/ of the trainer and select
it with `task/motion=g1/mixture_roto`.
"""
import argparse
import csv
import json
from datetime import date
from pathlib import Path

ROTO = "roto_bones_seed"
# (name in the configuration, directory under PKG/datasets, weight, filenames_path, shard, group), in the order and
# with the weights of mimic-lite's cfg/task/motion/g1/mixture.yaml
ENTRIES = [
    ("lafan", "lafan", 0.2, None, False, "generic sum: 0.7"),
    ("style100", "100style", 0.2, None, False, ""),
    ("sonic", ROTO, 0.3, None, True, ""),
    ("ground_motion", "ground-motions", 0.05, None, False, "ground sum: 0.05"),
    ("amass_hard", "amass-hard", 0.025, "views/train_dynamic.txt", False, "dynamic sum: 0.1"),
    ("extreme", "extreme-motions", 0.025, None, False, ""),
    ("extreme_demo", "extreme-demo", 0.025, None, False, ""),
    ("high_dynamic_sequences", "high-dynamic-sequences", 0.025, None, False, ""),
    ("sonic_strict_one_leg", ROTO, 0.1, "views/strict_one_leg.txt", False, "balance sum: 0.1"),
    ("real_pico", "real-pico", 0.05, None, False, "pico sum: 0.05"),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pkg", type=Path)
    ap.add_argument("--contact", type=Path, help="the table of contact_check.py --csv; without it the view is kept")
    ap.add_argument("--single-frac", type=float, default=0.9)
    ap.add_argument("--single-s", type=float, default=1.0)
    args = ap.parse_args()
    pkg = args.pkg.resolve()
    roto = pkg / "datasets" / ROTO
    if not (roto / "manifest.json").is_file():
        raise SystemExit(f"no {roto}/manifest.json: run to_any4hdmi.py first")

    view_file, rule_file = roto / "views" / "strict_one_leg.txt", roto / "views" / "strict_one_leg.json"
    if args.contact is None:
        if not view_file.is_file():
            raise SystemExit(f"no {view_file}: give --contact, the table of contact_check.py --csv")
        view = [ln.strip() for ln in view_file.read_text().splitlines() if ln.strip()]
        rule = json.loads(rule_file.read_text()) if rule_file.is_file() else {}
    else:
        with args.contact.open(newline="") as f:
            rows = list(csv.DictReader(f))
        if "single_frac" not in rows[0]:
            raise SystemExit(f"{args.contact} has no single_frac column: run contact_check.py of this checkout again")
        view = []
        for r in rows:
            day, key = r["stem"].split("__", 1)
            name = f"{day}/{key}.npz"
            if (float(r["single_frac"]) >= args.single_frac and float(r["single_s"]) >= args.single_s
                    and (roto / "motions" / name).is_file()):
                view.append(name)
        rule = {"single_frac": args.single_frac, "single_s": args.single_s}
        view_file.parent.mkdir(exist_ok=True)
        view_file.write_text("".join(n + "\n" for n in view))
        rule_file.write_text(json.dumps(rule) + "\n")

    lines = ["# @package task.command", "",
             "# MimicLite's g1/mixture.yaml with local copies of its public datasets and roto's BONES-SEED clips",
             "# in place of the `sonic` dataset. Written by tools/mimiclite_mixture.py of roto_T800pro.", "",
             "windowed_next_window_device: current", "windowed_pin_window_load: true", "motion_cfgs:"]
    table, missing, weight_ok = [], [], 0.0
    for name, folder, weight, view_path, shard, group in ENTRIES:
        root = pkg / "datasets" / folder
        ok = (root / "manifest.json").is_file()
        note = ""
        if ok and view_path and not (root / view_path).is_file():
            ok, note = False, f"its view {view_path} is missing"
        elif ok and view_path and not (root / view_path).read_text().strip():
            ok, note = False, f"its view {view_path} is empty"
        if group:
            lines.append(f"  # {group}")
        entry = [f"  {name}:", f'    path: "{root}"']
        if view_path:
            entry.append(f"    filenames_path: {view_path}")
        entry += [f"    weight: {weight}", "    full_motion: true"]
        if shard:
            entry.append("    shard: true")
        if not ok:
            entry = ["  # MISSING: " + (note or "not downloaded")] + ["  # " + ln[2:] for ln in entry]
            missing.append(name)
        else:
            weight_ok += weight
        lines += entry
        clips = hours = ""
        if (root / "manifest.json").is_file():
            m = json.loads((root / "manifest.json").read_text())
            clips, hours = m.get("num_motions", ""), m.get("total_hours", "")
            hours = f"{hours:.1f}" if isinstance(hours, (int, float)) else ""
            if view_path and (root / view_path).is_file():
                clips = f"{sum(1 for ln in (root / view_path).read_text().splitlines() if ln.strip())} of {clips}"
                hours = ""
        table.append((name, folder, weight, clips, hours, "ok" if ok else "MISSING" + (f": {note}" if note else "")))
    (pkg / "mixture_roto.yaml").write_text("\n".join(lines) + "\n")

    out = [f"# G1 training data for MimicLite, BONES-SEED retargeted by roto ({date.today().isoformat()})", "",
           "The motion datasets of MimicLite's G1 mixture (`cfg/task/motion/g1/mixture.yaml`), with roto's",
           "BONES-SEED clips in place of the `sonic` dataset. `mixture_roto.yaml` is the motion configuration.", "",
           "| entry | directory under datasets/ | weight | clips | hours | state |", "|---|---|---|---|---|---|"]
    out += [f"| {n} | {f} | {w} | {c} | {h} | {s} |" for n, f, w, c, h, s in table]
    out += ["", f"Weights of the entries present: {weight_ok:.3f} of 1.",
            f"`sonic_strict_one_leg` is this package's own view: {len(view)} clips on one foot"
            + (f" in at least {rule['single_frac']:g} of their frames with a foot down and for {rule['single_s']:g} s "
               "or longer" if rule else "") + ". The view of MimicLite is not public.",
            f"mixture_roto.yaml holds absolute paths and was written for {pkg}. After the package has been moved, "
            "write it again: `python3 mimiclite_mixture.py .` in the package directory.",
            "BONES-SEED is licensed by its provider: this package is for the holder's own training, not for "
            "redistribution."]
    if missing:
        out += ["", "Missing entries are commented out in mixture_roto.yaml; the trainer normalises the weights of "
                "the rest, so a missing entry changes the mixture: " + ", ".join(missing) + "."]
    (pkg / "PACKAGE.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
