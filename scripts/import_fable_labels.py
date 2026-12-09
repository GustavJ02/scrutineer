#!/usr/bin/env python3
"""Import the labeler agent's output (data/labels_fable.jsonl) as a separate labels entry (by: "fable").

Only categories go into the benchmark file (verdict, short answer, rule ids, confidence, flag types, recommendation).
Evidence quotes and flag details stay in data/. Gold fields, `source` and `status` are never touched.

    python scripts/import_fable_labels.py data/labels_fable.jsonl [--dry-run]
"""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

from scrutineer.eval.benchmark import load_questions
from scrutineer.eval.fable import parse_fable_jsonl, verify_against_rulebook
from scrutineer.eval.labels import add_labels, pairwise_agreement, render_pairwise

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("labels", type=Path, nargs="?", default=ROOT / "data" / "labels_fable.jsonl")
    ap.add_argument("--questions", type=Path, default=ROOT / "benchmark" / "questions" / "seed.jsonl")
    ap.add_argument("--db", type=Path, default=ROOT / "data" / "rulebook.db")
    ap.add_argument("--by", default="fable")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    questions = load_questions([a.questions])
    labels, problems = parse_fable_jsonl(a.labels.read_text(), questions)
    problems += verify_against_rulebook(labels, sqlite3.connect(a.db))
    for p in problems:
        print(f"WARNING: {p}")
    print(f"{len(labels)} labels parsed")
    if not a.dry_run:
        n = add_labels(a.questions, {k: v.to_parsed() for k, v in labels.items()}, a.by)
        print(f"wrote {n} label entries by {a.by!r} to {a.questions} (gold fields and status untouched)")
        print()
        qs = load_questions([a.questions])
        whos = ["claude_draft", *sorted({lab.by for q in qs for lab in q.labels})]
        print(render_pairwise(pairwise_agreement(qs, whos)))


if __name__ == "__main__":
    main()
