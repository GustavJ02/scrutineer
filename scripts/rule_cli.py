#!/usr/bin/env python3
"""Read-only rulebook lookup (the same tools the agents use), for people and for the labeler agent.

    python scripts/rule_cli.py get "T 11.8.3"        # a rule, a section ("T 11.8"), a chapter ("T 11") or an abbreviation
    python scripts/rule_cli.py follow "T 11.8.7"     # rules it refers to (with text) and rules that refer to it
    python scripts/rule_cli.py search "tire warmers" [--k 8] [--part T] [--bm25]

``search`` is hybrid (BM25 + dense) by default, which loads the embedding model (a few seconds); ``--bm25`` is
keyword-only and instant. Nothing is written; only ``data/rulebook.db`` is read.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # the pinned model is cached; never go to the network from a lookup
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

from scrutineer.config import load_named  # noqa: E402
from scrutineer.retrieval.embeddings import NullEmbedder  # noqa: E402
from scrutineer.retrieval.index import RuleIndex  # noqa: E402
from scrutineer.retrieval.settings import RetrievalSettings  # noqa: E402
from scrutineer.retrieval.tools import RuleTools  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PARTS = ("A", "T", "CV", "EV", "IN", "S", "D")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("get", help="read a rule, section, chapter or abbreviation").add_argument("rule_id")
    sub.add_parser("follow", help="cross-references of a rule").add_argument("rule_id")
    s = sub.add_parser("search", help="search the rules")
    s.add_argument("query")
    s.add_argument("--k", type=int, default=8)
    s.add_argument("--part", choices=PARTS)
    s.add_argument("--bm25", action="store_true", help="keyword-only (fast, no embedding model)")
    a = ap.parse_args()

    settings = RetrievalSettings(**load_named("retrieval", "default"))
    if a.cmd == "search" and not a.bm25:
        from scrutineer.retrieval.embeddings import E5Embedder

        index = RuleIndex(ROOT / "data" / "rulebook.db", E5Embedder(settings), settings)
    else:
        index = RuleIndex(ROOT / "data" / "rulebook.db", NullEmbedder(), settings)
    tools = RuleTools(index)
    if a.cmd == "get":
        print(tools.get_rule(a.rule_id)[0])
    elif a.cmd == "follow":
        print(tools.follow_refs(a.rule_id)[0])
    else:
        hits = index.search(a.query, a.k, part=a.part, mode="bm25" if a.bm25 else "hybrid")
        print("\n\n".join(tools._render_rule(h.id) for h in hits) or "No matching rules.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
