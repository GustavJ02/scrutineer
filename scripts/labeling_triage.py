#!/usr/bin/env python3
"""Write data/labeling_triage.md: the labeler agent's labels sorted into A-D by how much checking they need.

    python scripts/labeling_triage.py [--labels data/labels_fable.jsonl]

The file contains rule quotes, so it lives in data/ (gitignored).
"""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

from scrutineer.eval.benchmark import load_questions
from scrutineer.eval.fable import attach, parse_fable_jsonl, verify_against_rulebook
from scrutineer.eval.labels import agreement, render_agreement
from scrutineer.eval.triage import render_triage

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", type=Path, default=ROOT / "data" / "labels_fable.jsonl")
    ap.add_argument("--questions", type=Path, default=ROOT / "benchmark" / "questions" / "seed.jsonl")
    ap.add_argument("--db", type=Path, default=ROOT / "data" / "rulebook.db")
    ap.add_argument("--reserved", type=Path, default=ROOT / "data" / "labeler_reserved.txt")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "labeling_triage.md")
    a = ap.parse_args()
    questions = load_questions([a.questions])
    labels, problems = parse_fable_jsonl(a.labels.read_text(), questions)
    problems += verify_against_rulebook(labels, sqlite3.connect(a.db))
    attach(questions, labels)  # in memory: the triage does not depend on the import having been run
    reserved = a.reserved.read_text().split() if a.reserved.exists() else []
    a.out.write_text(render_triage(questions, labels, reserved, render_agreement(agreement(questions, "fable")), problems))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
