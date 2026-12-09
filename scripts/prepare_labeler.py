#!/usr/bin/env python3
"""Prepare the sandbox for the independent labeler agent (``.claude/agents/rule-labeler.md``).

1. Reserve a random sample of questions (stratified by tier) that the author labels blind first. Only ids are
   printed and stored (``data/labeler_reserved.txt``), never labels. Reusing an existing file keeps the sample
   stable; pass --reselect to draw again.
2. Build ``data/labeler/``, the only directory the agent may read: one sheet per remaining question
   (``q/<id>.md``: question, scenario and rule text only; no draft verdict, answer or gold ids, no instructions) and
   ``rulebook.txt`` (the rulebook text, for grep). All of it is gitignored.

    python scripts/prepare_labeler.py --reserve 2,3,3,2 --seed 20261209
"""

from __future__ import annotations

import argparse
import random
import sqlite3
import subprocess
from collections import defaultdict
from pathlib import Path

from scrutineer.config import load_named
from scrutineer.eval.benchmark import load_questions
from scrutineer.eval.labels import make_search_hits, write_sheets
from scrutineer.retrieval.embeddings import E5Embedder
from scrutineer.retrieval.index import RuleIndex
from scrutineer.retrieval.settings import RetrievalSettings

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", type=Path, default=ROOT / "benchmark" / "questions" / "seed.jsonl")
    ap.add_argument("--reserve", default="2,3,3,2", help="how many questions to reserve for tiers 1,2,3,4")
    ap.add_argument("--reserve-fraction", type=float, help="instead of --reserve: a stratified fraction of each tier")
    ap.add_argument("--reserved-file", type=Path, default=ROOT / "data" / "labeler_reserved.txt",
                    help="ids reserved for your blind labelling (created if missing; one file per question file)")
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--reselect", action="store_true")
    ap.add_argument("--extra-hits", type=int, default=4)
    a = ap.parse_args()
    questions = load_questions([a.questions])
    reserved_file = a.reserved_file
    if reserved_file.exists() and not a.reselect:
        reserved = reserved_file.read_text().split()
    else:
        by_tier: dict[int, list[str]] = defaultdict(list)
        for q in questions:  # only ids and tiers are used here
            by_tier[q.tier].append(q.id)
        if a.reserve_fraction is not None:
            counts = {t: round(len(ids) * a.reserve_fraction) for t, ids in by_tier.items()}
        else:
            counts = dict(zip((1, 2, 3, 4), (int(x) for x in a.reserve.split(",")), strict=True))
        rng = random.Random(a.seed)
        reserved = sorted(i for t, n in counts.items() for i in rng.sample(sorted(by_tier[t]), n))
        reserved_file.write_text("\n".join(reserved) + "\n")
    work = ROOT / "data" / "labeler"
    work.mkdir(parents=True, exist_ok=True)
    settings = RetrievalSettings(**load_named("retrieval", "default"))
    index = RuleIndex(ROOT / "data" / "rulebook.db", E5Embedder(settings), settings)
    hits = make_search_hits(index, a.extra_hits)
    con = sqlite3.connect(ROOT / "data" / "rulebook.db")
    written = write_sheets(work, questions, set(reserved), con, hits)  # only this question file's sheets are touched
    text = subprocess.run(["pdftotext", "-layout", "-enc", "UTF-8", str(ROOT / "data" / "FS_Rules_2027_v1.1.pdf"), "-"],
                          check=True, capture_output=True, text=True).stdout
    (work / "rulebook.txt").write_text(text)
    print(f"reserved for your blind labelling ({len(reserved)}): {' '.join(reserved)}")
    print(f"labeler workspace {work}: {len(written)} sheets written: {' '.join(written)}")


if __name__ == "__main__":
    main()
