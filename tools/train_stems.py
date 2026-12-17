#!/usr/bin/env python3
"""Write the stems of a stem list that a ``roto run`` solved without the QA flags to leave out.

    train_stems.py STEMS OUT [--drop FLAG ...] > stems_train.txt

STEMS is a list of select_stems.py (stems_main.txt of the current rules) and OUT the directory of ``roto run`` with
the ``summary.csv`` of ``summarize_run.py OUT --csv OUT/summary.csv``. A stem is kept when the table holds it and
its clip carries none of the flags of --drop (default ``stop``: the solve ended before its stationarity test held).
The order of STEMS stays. The counts go to stderr.
"""
import argparse
import csv
import sys
from collections import Counter
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stems", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--drop", nargs="*", default=["stop"], metavar="FLAG")
    args = ap.parse_args()
    with (args.out / "summary.csv").open(newline="") as f:
        flags = {r["stem"]: set(r["flags"].split()) for r in csv.DictReader(f)}
    stems = [ln.strip() for ln in args.stems.read_text().splitlines() if ln.strip()]
    why = Counter()
    for stem in stems:
        if stem not in flags:
            why["not solved or not in the run"] += 1
        elif flags[stem] & set(args.drop):
            why["flag " + " ".join(sorted(flags[stem] & set(args.drop)))] += 1
        else:
            why["kept"] += 1
            print(stem)
    print(f"{len(stems)} stems, {len(flags) - sum(s in flags for s in stems)} clips of the run are not in the list",
          file=sys.stderr)
    for k, n in why.most_common():
        print(f"  {k}: {n}", file=sys.stderr)


if __name__ == "__main__":
    main()
