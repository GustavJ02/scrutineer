#!/usr/bin/env python3
"""Standalone retrieval recall@k on the question files (default: all four), before/after an index change.

    python scripts/recall_check.py --save data/recall_before.json        # record
    python scripts/recall_check.py --compare data/recall_before.json     # compare the current index with it

The query is the question plus scenario (what the runner uses). Questions without gold rules are skipped
(recall is undefined for them). Output has no rule text.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scrutineer.config import load_named
from scrutineer.eval.benchmark import load_questions
from scrutineer.retrieval.embeddings import E5Embedder
from scrutineer.retrieval.index import RuleIndex
from scrutineer.retrieval.settings import RetrievalSettings

ROOT = Path(__file__).resolve().parents[1]
KS = ("5", "10", "20")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--questions", type=Path, nargs="+",
                    default=[ROOT / "benchmark" / "questions" / f"{n}.jsonl" for n in ("seed", "batch1", "batch2", "batch3")])
    ap.add_argument("--save", type=Path)
    ap.add_argument("--compare", type=Path)
    a = ap.parse_args()
    settings = RetrievalSettings(**load_named("retrieval", "default"))
    index = RuleIndex(ROOT / "data" / "rulebook.db", E5Embedder(settings), settings)
    now: dict[str, dict[str, float]] = {}
    for q in load_questions(a.questions):
        if q.gold_rule_ids:
            r = index.recall_at(q.question + (" " + q.scenario if q.scenario else ""), q.gold_rule_ids, (5, 10, 20))
            now[q.id] = {str(k): v for k, v in r.items()}
    mean = {k: sum(v[k] for v in now.values()) / len(now) for k in KS}
    print(f"index {index.fingerprint()[:12]}; {len(now)} questions; mean recall@5/10/20 = "
          + "/".join(f"{mean[k]:.3f}" for k in KS))
    if a.save:
        a.save.write_text(json.dumps({"fingerprint": index.fingerprint(), "recall": now}))
        print(f"saved {a.save}")
    if a.compare:
        before = json.loads(a.compare.read_text())["recall"]
        bm = {k: sum(before[i][k] for i in before) / len(before) for k in KS}
        print("before mean@5/10/20 = " + "/".join(f"{bm[k]:.3f}" for k in KS))
        worse = better = 0
        for i in sorted(set(before) & set(now)):
            b, n = [before[i][k] for k in KS], [now[i][k] for k in KS]
            if n != b:
                tag = "WORSE" if any(x < y - 1e-9 for x, y in zip(n, b)) else "better"
                worse += tag == "WORSE"
                better += tag == "better"
                print(f"  {i}: {[round(x, 2) for x in b]} -> {[round(x, 2) for x in n]}  {tag}")
        print(f"{better} questions better, {worse} worse, {len(set(before) & set(now)) - better - worse} unchanged")


if __name__ == "__main__":
    main()
