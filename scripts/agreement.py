#!/usr/bin/env python3
"""Pairwise agreement between every annotator of a benchmark file: the claude_draft gold labels and each `labels` entry
(gustav, fable, ...). Verdict agreement (tiers 2-4) with Cohen's kappa, tier-1 answers, rule-id sets and Jaccard.

    python scripts/agreement.py [--questions benchmark/questions/seed.jsonl] [--who claude_draft,gustav,fable]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from scrutineer.eval.benchmark import load_questions
from scrutineer.eval.labels import pairwise_agreement, render_pairwise

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--questions", type=Path, default=ROOT / "benchmark" / "questions" / "seed.jsonl")
    ap.add_argument("--who", help="comma-separated annotators (default: the draft and everyone who has labels)")
    a = ap.parse_args()
    qs = load_questions([a.questions])
    whos = a.who.split(",") if a.who else ["claude_draft", *sorted({lab.by for q in qs for lab in q.labels})]
    print(render_pairwise(pairwise_agreement(qs, whos)))


if __name__ == "__main__":
    main()
