#!/usr/bin/env python3
"""Recompute a run's results from its saved traces, e.g. after correcting a benchmark label. No model is called.

    python scripts/rescore.py runs/<run> [runs/<run> ...] [--benchmark benchmark/questions/*.jsonl] [--tag rescored]

Writes results.<tag>.jsonl, summary.<tag>.json, questions.<tag>.jsonl and rescore.<tag>.json into each run directory; the
original results are never changed. Without --benchmark the questions as they were at run time are used (this reproduces
the original results exactly). Questions whose text changed since the run are excluded and listed: the model answered
the old wording, so they must be run again. Use the new results with: python scripts/report.py runs/<run> --rescored <tag>
"""

from __future__ import annotations

import argparse
from pathlib import Path

from scrutineer.eval.rescore import rescore_run


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--benchmark", nargs="*", type=Path, help="question files to score against (default: the run's own snapshot)")
    ap.add_argument("--tag", default="rescored")
    a = ap.parse_args()
    for run in a.runs:
        info = rescore_run(run, benchmark=a.benchmark or None, tag=a.tag)
        ex = info["excluded"]
        print(f"{run.name}: {info['records']} results rescored ({info['benchmark'] if isinstance(info['benchmark'], str) else len(info['benchmark'])} benchmark)")
        if info["questions_with_changed_gold_since_the_run"]:
            print(f"  gold changed since the run for {len(info['questions_with_changed_gold_since_the_run'])} questions: "
                  f"{' '.join(info['questions_with_changed_gold_since_the_run'][:12])}")
        for k, v in ex.items():
            if v:
                print(f"  EXCLUDED {k}: {len(set(v))} questions ({' '.join(sorted(set(v))[:10])}): " +
                      ("they must be run again" if k == "question_text_changed" else "not scored"))


if __name__ == "__main__":
    main()
