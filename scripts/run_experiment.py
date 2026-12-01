#!/usr/bin/env python3
"""Run an experiment config. Example: python scripts/run_experiment.py configs/experiments/smoke_single_haiku.yaml"""

from __future__ import annotations

import argparse
from pathlib import Path

from scrutineer.eval.runner import run_experiment


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("experiment", type=Path)
    ap.add_argument("--limit", type=int, help="only the first N questions")
    ap.add_argument("--repeats", type=int, help="override the config's number of repeats")
    ap.add_argument("--dry-run", action="store_true", help="print the plan; make no API calls")
    a = ap.parse_args()
    run_experiment(a.experiment, limit=a.limit, repeats=a.repeats, dry_run=a.dry_run)


if __name__ == "__main__":
    main()
