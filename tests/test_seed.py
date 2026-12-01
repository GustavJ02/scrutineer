"""Guards on the committed seed set (no rulebook text involved)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from scrutineer.eval.benchmark import ROOT, check, load_questions

SEED = ROOT / "benchmark" / "questions" / "seed.jsonl"
DB = ROOT / "data" / "rulebook.db"


def test_seed_is_all_claude_draft_never_verified() -> None:
    qs = load_questions([SEED])
    assert len(qs) == 20
    assert {q.status for q in qs} == {"draft"}  # only the author marks questions verified
    assert {q.source for q in qs} == {"claude_draft"}
    assert {q.tier for q in qs} == {1, 2, 3, 4}


def test_seed_verdicts_balanced() -> None:
    counts = Counter(q.gold_verdict for q in load_questions([SEED]) if q.tier > 1)
    assert set(counts) == {"allowed", "not_allowed", "not_specified"}
    assert max(counts.values()) - min(counts.values()) <= 1


@pytest.mark.skipif(not DB.exists(), reason="rulebook DB not built (needs the PDF)")
def test_seed_matches_rule_db() -> None:
    problems = [p for p in check(load_questions([SEED]), DB) if p.startswith("ERROR")]
    assert problems == []
