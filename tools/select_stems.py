#!/usr/bin/env python3
"""Sort the stems of a BONES-SEED tree into the clips to retarget, the floor clips and the excluded clips.

    select_stems.py STEMS [--rules DIR] [--out-dir DIR]

STEMS lists one stem per line, ``<date>__<key>`` (the list of every ``<date>/<key>.bvh`` of the tree, mirrored
copies included; assets/t800pro/README.md gives the command). DIR/exclude.txt and DIR/floor.txt (default
assets/t800pro/bones_seed) hold one regular expression per line, searched in the key. A key that matches a line of
exclude.txt is excluded; else one that matches a line of floor.txt is a floor clip; every other key is a main clip.

The tool writes, into the output directory (default: the current one), ``stems_main.txt``, ``stems_floor.txt`` and
``stems_excluded.txt``, each with the original clips before the mirrored ones (keys that end in ``_M``), so a run
that stops early holds the originals first. It prints the count of each set and, per rule, the clips it takes and
up to five of their motion names.
"""
import argparse
import re
from collections import Counter
from pathlib import Path


def rules(path: Path) -> list[re.Pattern]:
    lines = [ln.strip() for ln in path.read_text().splitlines()]
    return [re.compile(ln) for ln in lines if ln and not ln.startswith("#")]


def motion(key: str) -> str:
    """The key without its take number, actor and mirror mark."""
    return re.sub(r"(_?\d{3}[a-z]?\d*)?(_ns)?__A\d+(_M)?$", "", key)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stems", type=Path)
    ap.add_argument("--rules", type=Path, default=Path("assets/t800pro/bones_seed"))
    ap.add_argument("--out-dir", type=Path, default=Path("."))
    args = ap.parse_args()
    sets = {"excluded": rules(args.rules / "exclude.txt"), "floor": rules(args.rules / "floor.txt")}
    out = {"main": [], "floor": [], "excluded": []}
    hits: dict[tuple[str, str], Counter] = {}
    for stem in filter(None, (ln.strip() for ln in args.stems.read_text().splitlines())):
        key = stem.split("__", 1)[1]
        for name, patterns in sets.items():
            rule = next((p.pattern for p in patterns if p.search(key)), None)
            if rule is not None:
                out[name].append(stem)
                hits.setdefault((name, rule), Counter())[motion(key)] += 1
                break
        else:
            out["main"].append(stem)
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
