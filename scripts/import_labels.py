#!/usr/bin/env python3
"""Import a filled-in blind review sheet as a separate labels entry and report agreement with the draft labels.

    python scripts/import_labels.py data/review_seed_blind.md [--questions benchmark/questions/seed.jsonl]
                                    [--by gustav] [--dry-run]

Only the `labels` list of the answered questions changes (an existing entry by the same annotator is replaced).
Gold fields, `source` and `status` are never touched: setting `status: verified` stays a manual edit.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from scrutineer.eval.benchmark import load_questions
from scrutineer.eval.labels import add_labels, agreement, pairwise_agreement, parse_sheet, render_agreement, render_pairwise

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sheet", type=Path)
    ap.add_argument("--questions", type=Path, default=ROOT / "benchmark" / "questions" / "seed.jsonl")
    ap.add_argument("--by", default="gustav")
    ap.add_argument("--dry-run", action="store_true", help="parse and report, but do not write the questions file")
    a = ap.parse_args()
    qs = load_questions([a.questions])
    labels, problems = parse_sheet(a.sheet.read_text(), qs)
    for p in problems:
        print(f"WARNING: {p}")
    print(f"{len(labels)} of {len(qs)} questions labelled in the sheet")
    if not a.dry_run:
        print(f"wrote {add_labels(a.questions, labels, a.by)} label entries by {a.by!r} to {a.questions}")
        qs = load_questions([a.questions])
    else:  # report on an in-memory copy
        import copy

        qs = copy.deepcopy(qs)
        from scrutineer.eval.benchmark import Label

        for q in qs:
            if q.id in labels:
                lab = labels[q.id]
                q.labels = [x for x in q.labels if x.by != a.by] + [
                    Label(by=a.by, verdict=lab.verdict, short_answer=lab.short_answer, rule_ids=lab.rule_ids,  # type: ignore[arg-type]
                          missing_fact=lab.missing_fact)
                ]
    print()
    print(render_agreement(agreement(qs, a.by)))
    whos = ["claude_draft", *sorted({lab.by for q in qs for lab in q.labels})]
    if len(whos) > 2:  # three or more annotators: also compare them pairwise
        print()
        print(render_pairwise(pairwise_agreement(qs, whos)))


if __name__ == "__main__":
    main()
