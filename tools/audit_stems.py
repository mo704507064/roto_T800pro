#!/usr/bin/env python3
"""List the motions of a stem list whose BONES-SEED metadata hints at a support, a prop or the floor.

    audit_stems.py STEMS METADATA_CSV [--out FILE] [--show NAME ...]

STEMS is a list written by select_stems.py (usually stems_main.txt); METADATA_CSV is metadata/seed_metadata_*.csv
of the dataset. The name rules of select_stems.py see only the file name; this tool reads the text descriptions
and the ``content_props`` and ``content_body_position`` columns of the same clips and prints, per motion name, the
clips, the words that matched and one description, most clips first. It changes nothing: the list is for a person
to read, since a mimed prop ("balances on a ledge") matches like a real one, and the columns are not reliable alone
(a lying exercise can carry the body position "standing").

--show NAME ... prints instead, for each of these motion names, the clips of the list, the values of the two
columns with their clip counts, and the 20 most frequent distinct descriptions.
"""
import argparse
import csv
import re
import sys
from collections import Counter
from pathlib import Path

from select_stems import motion

WORDS = {
    "support": r"\b(chairs?|bench|stool|sofa|couch|armchair|tables?|desk|bed|walls?|box(es)?|crate|stairs?|"
               r"staircase|steps? (up|down)|ladder|railing|handrail|platform|obstacles?|fence|vaults?|"
               r"climb\w*|lean(s|ing)? (on|against)|sit(s|ting)? (down )?(on|in|at)|seated|gets? up from)\b",
    "floor": r"\b(lying|lies|lays?|laying|on the (floor|ground)|on (their|his|her) (back|stomach|belly|side|knees)|"
             r"kneel\w*|crawl\w*|on all fours|prone|supine|rolls? (over|on|forward|backward)|falls? (down|to|on)|"
             r"collapses?|push[- ]?ups?|sit[- ]?ups?|handstand|cartwheel|somersault)\b",
}
TEXT = [f"content_natural_desc_{i}" for i in range(1, 5)] + ["content_technical_description",
                                                             "content_short_description"]


def show(args: argparse.Namespace, rows: dict[str, dict]) -> None:
    keys = [ln.strip().split("__", 1)[1] for ln in args.stems.read_text().splitlines() if ln.strip()]
    for name in args.show:
        clips = [rows[k] for k in keys if motion(k) == name and k in rows]
        print(f"===== {name}: {len(clips)} clips")
        for col in ("content_props", "content_body_position", "content_type_of_movement"):
            print(f"  {col}: {dict(Counter(r.get(col, '') for r in clips).most_common())}")
        texts = Counter(r.get(c, "").strip() for r in clips for c in TEXT)
        for text, n in [t for t in texts.most_common() if t[0]][:20]:
            if text:
                print(f"  {n:4d}  {text[:240]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stems", type=Path)
    ap.add_argument("metadata", type=Path)
    ap.add_argument("--out", type=Path, help="write the list here instead of printing it")
    ap.add_argument("--show", nargs="+", metavar="NAME", help="print every description of these motion names")
    args = ap.parse_args()
    with args.metadata.open(newline="", encoding="utf-8") as f:
        rows = {r["filename"]: r for r in csv.DictReader(f)}
    if args.show:
        show(args, rows)
        return
    patterns = {k: re.compile(v, re.IGNORECASE) for k, v in WORDS.items()}
    found: dict[str, dict] = {}
    position, props, missing, total = Counter(), Counter(), 0, 0
    for stem in filter(None, (ln.strip() for ln in args.stems.read_text().splitlines())):
        key = stem.split("__", 1)[1]
        row = rows.get(key) or rows.get(key.removesuffix("_M"))
        total += 1
        if row is None:
            missing += 1
            continue
        position[row.get("content_body_position", "")] += 1
        props[row.get("content_props", "")] += 1
        text = " | ".join(row.get(c, "") for c in TEXT)
        tags = {f"{k}:{m.group(0).lower()}" for k, p in patterns.items() for m in p.finditer(text)}
        if row.get("content_props", "0") not in ("", "0", "0.0"):
            tags.add(f"props={row['content_props']}")
        if row.get("content_body_position", "").lower() not in ("", "standing"):
            tags.add(f"position={row['content_body_position']}")
        if tags:
            entry = found.setdefault(motion(key), {"n": 0, "tags": set(), "text": row.get(TEXT[3]) or text})
            entry["n"] += 1
            entry["tags"] |= tags
    out = args.out.open("w", encoding="utf-8") if args.out else sys.stdout
    print(f"{total} clips, {missing} without metadata; {sum(e['n'] for e in found.values())} clips of "
          f"{len(found)} motions match", file=out)
    print("content_body_position:", dict(position.most_common()), file=out)
    print("content_props:", dict(props.most_common()), file=out)
    for name, e in sorted(found.items(), key=lambda kv: -kv[1]["n"]):
        print(f"{e['n']:5d}  {name}  [{', '.join(sorted(e['tags']))}]\n       {e['text'][:200]}", file=out)


if __name__ == "__main__":
    main()
