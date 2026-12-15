#!/usr/bin/env python3
"""Paired comparison of setups and verdict confusion of finished runs.

    python scripts/compare_setups.py runs/<run> [runs/<run> ...] --latest [--base single] [--out report]

Writes ``paired_vs_<base>.md`` and ``verdict_confusion.md`` (test split, tiers 2-4) to ``report/`` (gitignored) and prints them.
The paired table answers "is this setup better than the baseline, or is the difference within the noise of ~100 questions?".
"""

from __future__ import annotations

import argparse
from pathlib import Path

from scrutineer.config import ROOT
from scrutineer.eval.compare import confusion_table, paired_table
from scrutineer.eval.report import only_split, pick_runs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--base", default="single", help="the setup every other setup of a model is compared with")
    ap.add_argument("--latest", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "report")
    a = ap.parse_args()
    runs = only_split(pick_runs(a.runs, latest=a.latest), "test")
    a.out.mkdir(parents=True, exist_ok=True)
    paired, conf = paired_table(runs, a.base), confusion_table(runs)
    (a.out / f"paired_vs_{a.base}.md").write_text(paired + "\n")
    (a.out / "verdict_confusion.md").write_text(conf + "\n")
    print(paired + "\n\n" + conf)


if __name__ == "__main__":
    main()
