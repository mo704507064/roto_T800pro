#!/usr/bin/env python3
"""Sort the stems of a BONES-SEED tree into the clips to retarget, the floor clips and the excluded clips.

    select_stems.py STEMS [--metadata CSV] [--rules DIR] [--out-dir DIR]

STEMS lists one stem per line, ``<date>__<key>`` (the list of every ``<date>/<key>.bvh`` of the tree, mirrored
copies included; assets/t800pro/README.md gives the command). DIR/exclude.txt and DIR/floor.txt (default
assets/t800pro/bones_seed) hold one rule per line. A plain line is a regular expression searched in the key. A
line ``props: REGEX`` or ``position: REGEX`` is searched, case ignored, in the ``content_props`` or
``content_body_position`` column of the clip in CSV, metadata/seed_metadata_*.csv of the dataset (a mirrored clip
takes the row of its original); these rules tell apart clips of one motion name, and without --metadata they are
skipped. DIR/exclude_motions.txt and DIR/floor_motions.txt, when they exist, hold exact motion names (the key
without its take number, actor and mirror mark), one per line: the lists a person marks in the page of
review_gallery.py. A clip that matches a rule or a name of the exclude files is excluded; else one that matches the
floor files is a floor clip; every other clip is a main clip.

The tool writes, into the output directory (default: the current one), ``stems_main.txt``, ``stems_floor.txt`` and
``stems_excluded.txt``, each with the original clips before the mirrored ones (keys that end in ``_M``), so a run
that stops early holds the originals first. It prints the count of each set and, per rule, the clips it takes and
up to five of their motion names.
"""
import argparse
import csv
import re
from collections import Counter
from pathlib import Path

COLUMNS = {"props": "content_props", "position": "content_body_position"}


def rules(path: Path) -> list[tuple[str, str, re.Pattern]]:
    """(label, field, pattern) per rule; the field is "key" or a name of COLUMNS."""
    out = []
    for ln in (ln.strip() for ln in path.read_text().splitlines()):
        if not ln or ln.startswith("#"):
            continue
        m = re.match(rf"({'|'.join(COLUMNS)}):\s*(.+)$", ln)
        out.append((ln, m.group(1), re.compile(m.group(2), re.IGNORECASE)) if m else (ln, "key", re.compile(ln)))
    return out


def motions(path: Path) -> set[str]:
    """The motion names of a list file; empty without the file."""
    if not path.is_file():
        return set()
    return {ln.strip() for ln in path.read_text().splitlines() if ln.strip() and not ln.startswith("#")}


def motion(key: str) -> str:
    """The key without its take number, actor and mirror mark."""
    return re.sub(r"(_?\d{3}[a-z]?\d*)?(_ns)?__A\d+(_M)?$", "", key)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stems", type=Path)
    ap.add_argument("--metadata", type=Path, help="metadata/seed_metadata_*.csv, for the props: and position: rules")
    ap.add_argument("--rules", type=Path, default=Path("assets/t800pro/bones_seed"))
    ap.add_argument("--out-dir", type=Path, default=Path("."))
    args = ap.parse_args()
    sets = {"excluded": rules(args.rules / "exclude.txt"), "floor": rules(args.rules / "floor.txt")}
    listed = {name: motions(args.rules / f"{stem}_motions.txt") for name, stem in (("excluded", "exclude"),
                                                                                  ("floor", "floor"))}
    rows: dict[str, dict] = {}
    if args.metadata is not None:
        with args.metadata.open(newline="", encoding="utf-8") as f:
            rows = {r["filename"]: {c: r.get(col, "") for c, col in COLUMNS.items()} for r in csv.DictReader(f)}
    else:
        skipped = sum(field != "key" for rs in sets.values() for _, field, _ in rs)
        sets = {name: [r for r in rs if r[1] == "key"] for name, rs in sets.items()}
        print(f"no --metadata: {skipped} props: and position: rules skipped")
    out = {"main": [], "floor": [], "excluded": []}
    hits: dict[tuple[str, str], Counter] = {}
    missing = 0
    for stem in filter(None, (ln.strip() for ln in args.stems.read_text().splitlines())):
        key = stem.split("__", 1)[1]
        fields = {"key": key, "props": "", "position": ""}
        if rows:
            row = rows.get(key) or rows.get(key.removesuffix("_M"))
            missing += row is None
            fields.update(row or {})
        for name, rs in sets.items():
            rule = f"{name[:7]}_motions.txt" if motion(key) in listed[name] else None
            rule = rule or next((label for label, field, p in rs if p.search(fields[field])), None)
            if rule is not None:
                out[name].append(stem)
                hits.setdefault((name, rule), Counter())[motion(key)] += 1
                break
        else:
            out["main"].append(stem)
    if missing:
        print(f"{missing} clips without a metadata row: sorted by their name alone")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, stems in out.items():
        stems.sort(key=lambda s: s.endswith("_M"))     # stable: originals first, then the mirrored copies
        (args.out_dir / f"stems_{name}.txt").write_text("".join(s + "\n" for s in stems))
        mirrored = sum(s.endswith("_M") for s in stems)
        print(f"stems_{name}.txt: {len(stems)} clips ({len(stems) - mirrored} original, {mirrored} mirrored)")
    for (name, rule), names in sorted(hits.items(), key=lambda kv: (kv[0][0], -sum(kv[1].values()))):
        top = ", ".join(n for n, _ in names.most_common(5))
        print(f"  {name:8s} {rule:42s} {sum(names.values()):6d} clips, {len(names):4d} motions: {top}")


if __name__ == "__main__":
    main()
