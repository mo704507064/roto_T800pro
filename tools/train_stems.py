#!/usr/bin/env python3
"""Write the stems of a stem list that a ``roto run`` solved without the QA flags to leave out.

    train_stems.py STEMS OUT [--drop FLAG ...] [--contact CSV] [--max-other S] [--max-high S]
                   [--support CSV] [--max-run S] [--pose CSV] > stems_train.txt

STEMS is a list of select_stems.py (stems_main.txt of the current rules) and OUT the directory of ``roto run`` with
the ``summary.csv`` of ``summarize_run.py OUT --csv OUT/summary.csv``. A stem is kept when the table holds it and
its clip carries none of the flags of --drop (default ``stop``: the solve ended before its stationarity test held).
With --contact, the table of contact_check.py, a stem is also dropped when its clip rests on the ground with a body
that is no foot for --max-other seconds or longer (default 1.0) or stands 10 cm or more in the air for --max-high
seconds or longer (default 0.4). With --support, the table of support_check.py, a stem is also dropped when the
zero-moment point of its clip stays outside the feet for --max-run seconds or longer (default 1.0): a pose held where
the feet cannot hold it; the steps of a fast gait leave the feet for a fraction of that. With --pose, the table of
pose_check.py, a stem that the table holds is dropped: a joint went where the motion cannot have asked it to. The
order of STEMS stays.
The counts go to stderr.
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
    ap.add_argument("--contact", type=Path, help="the table of contact_check.py --csv")
    ap.add_argument("--max-other", type=float, default=1.0)
    ap.add_argument("--max-high", type=float, default=0.4)
    ap.add_argument("--support", type=Path, help="the table of support_check.py --csv")
    ap.add_argument("--max-run", type=float, default=1.0)
    ap.add_argument("--pose", type=Path, help="the table of pose_check.py --csv")
    args = ap.parse_args()
    pose = set()
    if args.pose is not None:
        with args.pose.open(newline="") as f:
            pose = {r["stem"] for r in csv.DictReader(f)}
    support = {}
    if args.support is not None:
        with args.support.open(newline="") as f:
            support = {r["stem"]: float(r["run_s"]) for r in csv.DictReader(f)}
    contact = {}
    if args.contact is not None:
        with args.contact.open(newline="") as f:
            contact = {r["stem"]: (float(r["other_s"]), float(r["high_s"])) for r in csv.DictReader(f)}
    with (args.out / "summary.csv").open(newline="") as f:
        flags = {r["stem"]: set(r["flags"].split()) for r in csv.DictReader(f)}
    stems = [ln.strip() for ln in args.stems.read_text().splitlines() if ln.strip()]
    why = Counter()
    for stem in stems:
        if stem not in flags:
            why["not solved or not in the run"] += 1
        elif flags[stem] & set(args.drop):
            why["flag " + " ".join(sorted(flags[stem] & set(args.drop)))] += 1
        elif contact.get(stem, (0.0, 0.0))[0] >= args.max_other:
            why[f"a body that is no foot on the ground for {args.max_other} s"] += 1
        elif contact.get(stem, (0.0, 0.0))[1] >= args.max_high:
            why[f"stands in the air for {args.max_high} s"] += 1
        elif support.get(stem, 0.0) >= args.max_run:
            why[f"zero-moment point outside the feet for {args.max_run} s"] += 1
        elif stem in pose:
            why["a joint where the motion cannot have asked it to go"] += 1
        else:
            why["kept"] += 1
            print(stem)
    print(f"{len(stems)} stems, {len(flags) - sum(s in flags for s in stems)} clips of the run are not in the list",
          file=sys.stderr)
    for k, n in why.most_common():
        print(f"  {k}: {n}", file=sys.stderr)


if __name__ == "__main__":
    main()
