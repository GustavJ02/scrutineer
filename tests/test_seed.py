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


def test_every_not_specified_in_the_evaluation_files_is_a_named_deferral() -> None:
    """The definition says not_specified is only for a case that a rule itself leaves to the Event Handbook (or another document
    outside the rulebook). So in every non-dev question file, a not_specified question must have a gold rule whose text defers
    to it. (seed.jsonl is the dev split; its five older not_specified labels are ambiguity-based and are not evaluated.)"""
    import sqlite3
    from pathlib import Path

    import pytest

    from scrutineer.eval.benchmark import load_questions

    root = Path(__file__).resolve().parents[1]
    db = root / "data" / "rulebook.db"
    if not db.exists():
        pytest.skip("the rule database is not on this machine (it is gitignored)")
    con = sqlite3.connect(db)
    checked = 0
    for f in sorted((root / "benchmark" / "questions").glob("*.jsonl")):
        if f.name == "seed.jsonl":
            continue
        for q in load_questions([f]):
            if q.gold_verdict != "not_specified":
                continue
            texts = [con.execute("SELECT text FROM nodes WHERE id=?", (r,)).fetchone()[0] for r in q.gold_rule_ids]
            assert any("Event Handbook" in " ".join(t.split()) for t in texts), f"{q.id}: no gold rule defers to the Event Handbook"
            checked += 1
    assert checked >= 10  # batch 3
