#!/usr/bin/env python3
"""Build the tables, LaTeX, figure and failure export for the report from finished runs.

    python scripts/report.py runs/<run> [runs/<run> ...] [--latest] [--out report]

Outputs in ``report/`` (gitignored: the failure export contains model answers): main_table.{md,tex}, tier_table.{md,tex}, verdict_recall.{md,tex} and
accuracy_vs_tokens.{png,pdf} on the TEST split only, dev_vs_test.{md,tex} (dev = seed questions), failures.csv (every wrong
answer of both splits, with an empty ``failure_category`` column to annotate).
Two runs of one (model, setup) cell are an error unless --latest picks the newest.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from scrutineer.config import ROOT
from scrutineer.eval.report import build_report, only_split, pick_runs, unsplit_count


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "report")
    ap.add_argument("--latest", action="store_true", help="when a cell has several runs, take the newest")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--rescored", metavar="TAG", help="use the results made by scripts/rescore.py --tag TAG instead of the originals")
    a = ap.parse_args()
    runs = pick_runs(a.runs, latest=a.latest, tag=a.rescored)
    written = build_report(runs, a.out, figures=not a.no_figures)
    print(f"{len(runs)} runs ({len({r.model for r in runs})} models) -> {a.out}")
    if unfrozen := [r.run_id for r in runs if (r.config.get("prompt_freeze") or {}).get("override_used")]:
        print(f"WARNING: {len(unfrozen)} runs were made with --allow-unfrozen (prompts differed from the freeze): {', '.join(unfrozen)}")
    if n := unsplit_count(runs):
        print(f"WARNING: {n} records have no split (question not found in the benchmark); they are in neither table")
    if not any(r.records for r in only_split(runs, "test")):
        print("WARNING: no test-split records in these runs, so the main table and the figure are empty")
    for name, p in written.items():
        print(f"  {name}: {p}")
    print("\n" + (a.out / "main_table.md").read_text())


if __name__ == "__main__":
    main()
