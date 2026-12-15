#!/usr/bin/env python3
"""Run cells of the experiment grid unattended, one process per cell; re-run the same command to resume.

    python scripts/run_grid.py --group api --dry-run                 # which cells are complete / partial / missing
    python scripts/run_grid.py --group api                           # all Claude cells, cheapest first (Haiku before Sonnet)
    python scripts/run_grid.py --group api --models claude-haiku-5-5 --setups single     # one cell as an end-to-end check
    python scripts/run_grid.py --group local --stage first --parallel 1                   # on the GPU machine

A finished cell is skipped; a cell that stopped half-way is run again in a new run directory. A cell the prompt freeze refuses is
listed as REFUSED (freeze the prompts first, or --allow-unfrozen, which is logged in the run). Output of each cell: logs/<cell>.log.
Does not show accuracy while it runs; use scripts/report.py afterwards.
"""

from __future__ import annotations

import argparse
import sys

from scrutineer.config import load_yaml
from scrutineer.grid import GRID_PATH
from scrutineer.gridrun import all_cells, limit_threads, run_cells, select


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", choices=sorted(load_yaml(GRID_PATH)["groups"]), help="api, local, home_4b, home_9b")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--setups", nargs="*")
    ap.add_argument("--stage", help="a pass of the grid: first / second (local), all (api), core / multi / control (home)")
    ap.add_argument("--parallel", type=int, default=1, help="cells at the same time (each cell has its own concurrency)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--allow-unfrozen", action="store_true")
    a = ap.parse_args()
    cells = select(all_cells(), group=a.group, models=a.models, setups=a.setups, stage=a.stage)
    if not cells:
        print("no cell matches")
        return 1
    if not a.dry_run:
        print(f"threads per cell process: {limit_threads(min(a.parallel, len(cells)))} (so that parallel cells do not starve each other)")
    res = run_cells(cells, parallel=a.parallel, allow_unfrozen=a.allow_unfrozen, dry_run=a.dry_run)
    print(f"\nskipped {len(res['skipped'])}, ran {len(res['ran'])}, failed {len(res['failed'])}, refused {len(res['refused'])}, "
          f"busy (run by another runner) {len(res['busy'])}")
    return 1 if res["failed"] or res["refused"] else 0


if __name__ == "__main__":
    sys.exit(main())
