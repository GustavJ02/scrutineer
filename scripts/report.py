#!/usr/bin/env python3
"""Build the tables, LaTeX, figure and failure export for the report from finished runs.

    python scripts/report.py runs/<run> [runs/<run> ...] [--latest] [--out report]

Outputs in ``report/`` (gitignored: the failure export contains model answers): main_table.{md,tex}, tier_table.{md,tex},
accuracy_vs_tokens.{png,pdf}, failures.csv (every wrong answer, with an empty ``failure_category`` column to annotate).
Two runs of one (model, setup) cell are an error unless --latest picks the newest.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from scrutineer.config import ROOT
from scrutineer.eval.report import build_report, pick_runs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "report")
    ap.add_argument("--latest", action="store_true", help="when a cell has several runs, take the newest")
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args()
    runs = pick_runs(a.runs, latest=a.latest)
    written = build_report(runs, a.out, figures=not a.no_figures)
    print(f"{len(runs)} runs ({len({r.model for r in runs})} models) -> {a.out}")
    for name, p in written.items():
        print(f"  {name}: {p}")
    print("\n" + (a.out / "main_table.md").read_text())


if __name__ == "__main__":
    main()
