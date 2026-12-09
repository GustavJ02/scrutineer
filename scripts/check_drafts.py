#!/usr/bin/env python3
"""Run the mechanical gates (src/scrutineer/eval/quality.py) on drafted questions.

    python scripts/check_drafts.py data/drafting/out_1.jsonl [--packets data/drafting/packets_b1.jsonl]

One JSON object per line: the benchmark fields (id, tier, question, scenario, gold_verdict, gold_answer,
accepted_answers, gold_rule_ids) plus ``_notes``. source, status, labels and the changelog flags are filled in here;
nothing is written. Exit code 1 if any error was found, so a drafter can loop until the file passes.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

from scrutineer.eval.benchmark import load_questions
from scrutineer.eval.quality import balance_report, load_slots, read_drafts, run_gates

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("drafts", type=Path)
    ap.add_argument("--packets", type=Path, default=ROOT / "data" / "drafting" / "packets_b1.jsonl")
    ap.add_argument("--existing", type=Path, nargs="*", default=[ROOT / "benchmark" / "questions" / "seed.jsonl"])
    a = ap.parse_args()
    db = ROOT / "data" / "rulebook.db"
    qs, notes, problems = read_drafts(a.drafts, sqlite3.connect(db))
    issues = run_gates(qs, notes, load_slots(a.packets), db, load_questions([f for f in a.existing if f.exists()]), problems)
    for msg, level in issues:
        print(f"{level.upper():5} {msg}")
    errors = sum(level == "error" for _, level in issues)
    print(f"\n{len(qs)} drafts, {errors} errors, {len(issues) - errors} warnings")
    print(balance_report(qs))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
