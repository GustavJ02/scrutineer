#!/usr/bin/env python3
"""Print tokens, calls and speed of a finished run:  python scripts/speed_summary.py runs/<run>

For timing a model on a machine (see configs/experiments/speedtest_*.yaml). Output contains no rule text.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from scrutineer.eval.speed import summarise_run


def main() -> None:
    s = summarise_run(Path(sys.argv[1]))
    pq = s.pop("per_question")
    print(f"{'id':8s} tier  wall_s  calls      in    out  stop")
    for q in pq:
        print(f"{q['id']:8s} {q['tier']:>4}  {q['wall_s']:>6}  {q['calls']:>5}  {q['in']:>6}  {q['out']:>5}  {q['stop']}")
    print()
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
