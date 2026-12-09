from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from scrutineer.eval.benchmark import ROOT, Question, load_questions
from scrutineer.eval.drafting import GARBLED, PART_QUOTA, TIER_PLAN, build_slots, draw_reserved, summary
from scrutineer.eval.quality import balance_report, check_question, longest_common_run, near_duplicates
from scrutineer.retrieval.index import RuleIndex
from scrutineer.verdicts import DEFINITIONS, Verdict

DB = ROOT / "data" / "rulebook.db"
SEED = ROOT / "benchmark" / "questions" / "seed.jsonl"


def test_brief_uses_the_shared_definitions_and_names_the_trap() -> None:
    text = (ROOT / "benchmark" / "DRAFTING_BRIEF.md").read_text()
    for v in Verdict:
        assert f"- {v.value}: {DEFINITIONS[v]}" in text or f"- {v.value} (tier 1 only; `gold_verdict` is null): {DEFINITIONS[v]}" in text, v
    assert "is **not** `not_specified`" in text and "_notes.facts" in text and "check_drafts.py" in text
    assert "_notes.risky_reading" in text and "What goes into `gold_rule_ids`" in text and "Scoping a question" in text


@pytest.mark.skipif(not DB.exists(), reason="rulebook DB not built")
def test_slots_follow_the_plan_and_the_constraints() -> None:
    con = sqlite3.connect(DB)
    used = {g for q in load_questions([SEED]) for g in q.gold_rule_ids}
    slots = build_slots(con, used, seed=1, prefix="b1")
    assert len(slots) == sum(p[0] for p in TIER_PLAN.values()) == sum(PART_QUOTA.values()) == 80
    s = summary(slots)
    assert s["per_tier"] == {t: p[0] for t, p in TIER_PLAN.items()} and s["changed"] == 24 and s["ns_hunts"] == 8
    assert s["cross_part_of_tiers_3_4"] == "20/48"
    seeds = [x.seed for x in slots]
    assert len(set(seeds)) == 80 and not set(seeds) & used and not set(seeds) & GARBLED  # unique, unused, not garbled
    assert all(x.id.startswith("b1-t") for x in slots) and len({x.id for x in slots}) == 80
    for x in slots:
        row = con.execute("SELECT figure_ids, figure_refs, has_table FROM nodes WHERE id=?", (x.seed,)).fetchone()
        assert row == ("[]", "[]", 0)  # no figure or table seeds
        ids = [r.id for r in x.packet]
        assert ids[0] == x.seed and len(ids) == len(set(ids)) and not set(ids) & used
        if x.changed:
            assert x.packet[0].changed
        if x.cross_part:
            assert x.partner and x.packet[1].id == x.partner and x.packet[1].part != x.packet[0].part
        if x.tier == 1:
            assert any(ch.isdigit() for ch in x.packet[0].text)
    assert {x.seed.split(" ")[0] for x in slots} == {"A", "T", "CV", "EV", "IN", "S", "D"}  # every part is covered
    again = build_slots(con, used, seed=1, prefix="b1")
    assert [(x.id, x.seed) for x in again] == [(x.id, x.seed) for x in slots]  # deterministic
    assert [x.seed for x in build_slots(con, used, seed=2, prefix="b1")] != seeds
    reserved = draw_reserved(slots, 0.2, seed=1)
    assert len(reserved) == 16 and set(reserved) <= {x.id for x in slots}
    assert [sum(i.startswith(f"b1-t{t}-") for i in reserved) for t in (1, 2, 3, 4)] == [2, 4, 6, 4]  # stratified
    assert reserved == draw_reserved(slots, 0.2, seed=1)


def q(qid: str = "b1-t2-01", tier: int = 2, verdict: str | None = "allowed", gold: list[str] | None = None,
      question: str = "A team fits a plain bracket. Is it fine?", scenario: str | None = None, answer: str = "Yes, it is fine.") -> Question:
    return Question(id=qid, tier=tier, question=question, scenario=scenario, gold_verdict=verdict if tier > 1 else None,  # type: ignore[arg-type]
                    gold_answer=answer, gold_rule_ids=gold if gold is not None else ["A 1.1.1"], source="claude_draft")


def codes(issues: list) -> set[str]:  # type: ignore[type-arg]
    return {i.code for i in issues}


def test_longest_common_run() -> None:
    assert longest_common_run("a b c d e".split(), "x b c d y".split()) == 3
    assert longest_common_run([], ["a"]) == 0 and longest_common_run(["a"], ["b"]) == 0


def test_gates_catch_leaks_ids_and_gaps(index: RuleIndex) -> None:
    con = index.con
    ok = {"risky_reading": "someone could say not_allowed, but nothing forbids it"}
    assert codes(check_question(q(), con, {}, None)) == {"no_risky_reading"}  # tiers 2-4 must argue the other reading away
    assert codes(check_question(q(), con, ok, None)) == set()
    assert "rule_id_in_text" in codes(check_question(q(question="Does A 1.1.1 apply to the bracket?"), con, ok, None))
    copied = "First rule that is long enough to wrap onto a second line of text and continues here"  # from the synthetic rule
    assert "leak_question" in codes(check_question(q(question=f"Is it true that {copied}?"), con, ok, None))
    assert "leak_answer" in codes(check_question(q(answer=copied), con, ok, None))
    assert "no_scenario" in codes(check_question(q(tier=4, verdict="allowed"), con, {}, None))
    assert "tier1_not_a_value" in codes(check_question(q(tier=1, answer="it depends on the situation and on many things"), con, {}, None))
    assert codes(check_question(q(tier=1, answer="75 mm"), con, {}, None)) == set()  # lookups need no risky reading
    assert "ns_without_reason" in codes(check_question(q(verdict="not_specified"), con, {}, None))
    assert "ns_without_reason" not in codes(check_question(q(verdict="not_specified"), con, {**ok, "ambiguity": "two readings of 'secured'"}, None))


def test_completeness_claims_must_appear_in_the_scenario(index: RuleIndex) -> None:
    sc = "The wall thickness is 1.5 mm and the vehicle is an EV."
    good = {"facts": [{"fact": "wall", "rule_id": "A 1.1.1", "scenario_phrase": "wall thickness is 1.5 mm"}], "risky_reading": "x"}
    bad = {"facts": [{"fact": "wall", "rule_id": "A 1.1.1", "scenario_phrase": "wall thickness is 2.0 mm"}], "risky_reading": "x"}
    t3 = q(tier=3, scenario=sc)
    assert "fact_not_in_scenario" not in codes(check_question(t3, index.con, good, None))
    assert "fact_not_in_scenario" in codes(check_question(t3, index.con, bad, None))
    assert "no_facts_claimed" in codes(check_question(t3, index.con, {"risky_reading": "x"}, None))


def test_slot_constraints_are_checked(index: RuleIndex) -> None:
    from scrutineer.eval.drafting import Slot

    slot = Slot("b1-t3-01", 3, True, True, False, "A 1.1.1", "EV 1.1.1")
    issues = codes(check_question(q(tier=3, gold=["A 1.1.1"]), index.con, {"risky_reading": "x"}, slot))
    assert {"slot_changed", "slot_cross_part"} <= issues
    changed = q(tier=3, gold=["A 1.1.2", "EV 1.1.1"])
    changed.changed_direct = True  # A 1.1.2 is in the synthetic changelog
    assert not {"slot_changed", "slot_cross_part", "slot_tier"} & codes(check_question(changed, index.con, {"risky_reading": "x"}, slot))
    assert "slot_tier" in codes(check_question(q(tier=2), index.con, {"risky_reading": "x"}, slot))


def test_near_duplicates_and_balance() -> None:
    a = q("b1-t2-01", question="A team bolts the master cylinder to the chassis floor with two bolts. Is that allowed?")
    b = q("b1-t2-02", question="A team bolts the master cylinder to the chassis floor with two bolts. Is that fine?")
    c = q("b1-t2-03", question="Can the push bar be blue?", gold=["A 1.1.2"])
    dup = near_duplicates([a, b, c], [])
    assert [(i.qid, i.code) for i in dup] == [("b1-t2-01", "near_duplicate")]
    other = near_duplicates([c], [q("t2-09", question="Can the push bar be blue?", gold=["A 1.1.2"])])
    assert other and other[0].code == "near_duplicate"  # also against the existing questions
    same_gold = near_duplicates([q("x1", question="Wholly different wording about tires and rims"), q("x2", question="Another topic: brake lines and fittings")], [])
    assert [i.code for i in same_gold] == ["same_gold"]
    rep = balance_report([a, b, c], {1: 12, 2: 20, 3: 28, 4: 20})
    assert "t2=3/20" in rep and "allowed=3" in rep and "not_specified: 0/3" in rep


@pytest.mark.skipif(not SEED.exists(), reason="seed file missing")
def test_existing_seed_passes_the_text_gates_except_known_style() -> None:
    """The gates are meant for new drafts; this only checks they run on real questions without crashing."""
    if not DB.exists():
        pytest.skip("rulebook DB not built")
    con = sqlite3.connect(DB)
    for question in load_questions([SEED]):
        check_question(question, con, {}, None)


def test_assemble_batch_refuses_on_errors_and_strips_notes(tmp_path: Path) -> None:
    import json
    import subprocess
    import sys

    if not DB.exists():
        pytest.skip("rulebook DB not built")
    packets = ROOT / "data" / "drafting" / "packets_b1.jsonl"
    if not packets.exists():
        pytest.skip("no packets drawn")
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"id": "b1-t2-01", "tier": 2, "question": "Does T 3.2.1 apply?", "scenario": None, "gold_verdict": "allowed",
                               "gold_answer": "Yes.", "gold_rule_ids": ["T 2.7.3"], "_notes": {}}) + "\n")
    out = tmp_path / "out.jsonl"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "assemble_batch.py"), str(bad), "--out", str(out), "--allow-partial"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 1 and "rule_id_in_text" in r.stdout and not out.exists()  # nothing is written on an error
