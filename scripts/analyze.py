#!/usr/bin/env python3
"""Compare runs: python scripts/analyze.py runs/<id> [runs/<id> ...] [--tier 1|2|3|4]

Recomputes the summary from results.jsonl, so metric changes apply to old runs too."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scrutineer.eval.aggregate import render_table, summarise


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--tier", default="overall", choices=["overall", "1", "2", "3", "4"])
    a = ap.parse_args()
    summaries = {}
    for run in a.runs:
        cfg = json.loads((run / "config.resolved.json").read_text())
        recs = [json.loads(line) for line in (run / "results.jsonl").read_text().splitlines() if line.strip()]
        name = f"{cfg['experiment']['name']} [{cfg['config_hash'][:6]}]"
        summaries[name] = summarise(recs, cfg["model"]["pricing_verified"])
    print(render_table(summaries, a.tier))


if __name__ == "__main__":
    main()
