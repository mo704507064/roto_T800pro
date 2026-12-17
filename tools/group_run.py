#!/usr/bin/env python3
"""Group the per-clip table of summarize_run.py by motion name.

    group_run.py OUT [--height NAME ...]

OUT is the directory of ``roto run`` with the ``summary.csv`` that ``summarize_run.py OUT --csv OUT/summary.csv``
wrote. The motion name is the clip key without its take number, actor and mirror mark. The tool prints

- per QA flag ``source_floor`` and ``stop``, the motions with the most flagged clips, beside the clips of the motion;
- the 40 motions of 8 clips or more with the highest median ``ground_slip_cms_p95``, with their clips and their
  median stance slip (``slip_cms``) and hover;
- the clips whose ``ground_slip_cms_p95`` is over 100 cm/s and their median stance slip;
- with ``--height NAME ...``, the median root height of up to 8 clips of each of these motions, which tells a standing
  motion from a kneeling one.
"""
import argparse
import csv
import statistics as st
from collections import defaultdict
from pathlib import Path

import numpy as np

from select_stems import motion


def num(row: dict, key: str) -> float | None:
    try:
        v = float(row[key])
    except ValueError:
        return None
    return v if v == v else None


def med(rows: list[dict], key: str) -> float:
    v = [x for x in (num(r, key) for r in rows) if x is not None]
    return st.median(v) if v else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--height", nargs="+", default=[], metavar="NAME")
    args = ap.parse_args()
    with (args.out / "summary.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    by = defaultdict(list)
    for r in rows:
        by[motion(r["stem"].split("__", 1)[1])].append(r)
    print(f"{len(rows)} clips, {len(by)} motions")
    for flag, top in (("source_floor", 40), ("stop", 25)):
        hit = sorted(((sum(flag in r["flags"].split() for r in rs), len(rs), m) for m, rs in by.items()), reverse=True)
        print(f"\n== {flag}: flagged clips / clips of the motion")
        for n, total, m in hit[:top]:
            if n:
                print(f"  {n:4d} / {total:4d}  {m}")
    print("\n== highest median ground_slip_cms_p95, motions of 8 clips or more: clips, ground slip, stance slip, "
          "hover mm")
    big = sorted(((med(rs, "ground_slip_cms_p95"), m, rs) for m, rs in by.items() if len(rs) >= 8),
                 key=lambda t: -t[0])
    for g, m, rs in big[:40]:
        print(f"  {len(rs):4d}  {g:6.0f}  {med(rs, 'slip_cms'):5.1f}  {med(rs, 'hover_mm_med'):5.1f}  {m}")
    over = [r for r in rows if (num(r, "ground_slip_cms_p95") or 0) > 100]
    print(f"\nclips with ground_slip_cms_p95 over 100: {len(over)}; their median stance slip "
          f"{med(over, 'slip_cms'):.2f} cm/s")
    if args.height:
        print("\n== root height (median over the frames, then over up to 8 clips, m)")
    for m in args.height:
        zs = []
        for r in by.get(m, [])[:8]:
            date, key = r["stem"].split("__", 1)
            npz = args.out / date / f"{key}.npz"
            if npz.is_file():
                zs.append(float(np.median(np.load(npz)["qpos"][:, 2])))
        print(f"  {m:20s} {len(by.get(m, [])):4d} clips  "
              + (f"{st.median(zs):.3f} (lowest clip {min(zs):.3f})" if zs else "no file"))


if __name__ == "__main__":
    main()
