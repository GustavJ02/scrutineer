from __future__ import annotations

from pathlib import Path

import pytest

from scrutineer.eval.benchmark import Question, load_questions
from scrutineer.eval.labels import (
    add_labels,
    agreement,
    cohen_kappa,
    parse_sheet,
    reading_pool,
    render_agreement,
    render_blind_sheet,
)
from scrutineer.retrieval.index import RuleIndex


def mk(qid: str, tier: int, verdict: str | None, gold: list[str], answer: str = "an answer") -> Question:
    return Question(id=qid, tier=tier, question=f"Question {qid}?", scenario="Some scenario." if qid == "q1" else None,
                    gold_verdict=verdict, gold_answer=answer, gold_rule_ids=gold, source="claude_draft")  # type: ignore[arg-type]


QS = [mk("q1", 2, "allowed", ["A 1.1.1"], "SECRET-ANSWER-1"),
      mk("q2", 1, None, ["A 1.1.3"], "25 mm"),
      mk("q3", 3, "not_specified", [], "SECRET-ANSWER-3"),
      mk("q4", 2, "not_allowed", ["EV 1.1.1"], "SECRET-ANSWER-4")]


def test_reading_pool_adds_cross_references_in_rulebook_order(index: RuleIndex) -> None:
    pool, others = reading_pool(index.con, ["A 1.1.1"])
    assert pool == ["A 1.1.1", "A 1.1.2", "EV 1.1.1"] and others == []


def test_blind_sheet_hides_draft_labels_and_shows_rule_text(index: RuleIndex) -> None:
    sheet = render_blind_sheet(QS, index.con)
    for secret in ("SECRET-ANSWER", "gold", "Gold", "not_specified\n", "claude_draft"):
        assert secret not in sheet.split("## q1")[1], secret
    assert "Question q1?" in sheet and "Some scenario." in sheet
    assert "Cells are glued" in sheet  # cross-referenced rule EV 1.1.1 is shown for q1
    assert sheet.count("- verdict:") == 4 and sheet.count("- rule_ids:") == 4
    assert "(no rule text pre-selected" in sheet.split("## q3")[1].split("## q4")[0]


def test_extra_hits_are_mixed_in_so_gold_is_not_identifiable(index: RuleIndex) -> None:
    sheet = render_blind_sheet([QS[1]], index.con, lambda q: ["A 1.1.1"])
    shown = [ln for ln in sheet.splitlines() if ln.startswith("> **")]
    assert [ln.split("**")[1] for ln in shown] == ["A 1.1.1", "A 1.1.3"]  # rulebook order, no markers
    assert "search hits" in sheet.split("## q2")[0]


FILLED = """\
## q1 · tier 1
- verdict: `allowed`
- short_answer:
- rule_ids: a 1.1.1, EV 1.1.1

## q2 · tier 1
- verdict:
- short_answer: 25.0 millimetres
- rule_ids: A 1.1.3

## q3 · tier 3
- verdict: not specified
- short_answer:
- rule_ids: none

## q4 · tier 2
- verdict:
- short_answer:
- rule_ids:
"""


def test_parse_sheet_variants_and_unlabelled_questions() -> None:
    labels, problems = parse_sheet(FILLED, QS)
    assert set(labels) == {"q1", "q2", "q3"}  # q4 left empty: not labelled
    assert labels["q1"].verdict == "allowed" and labels["q1"].rule_ids == ["A 1.1.1", "EV 1.1.1"]
    assert labels["q2"].verdict is None and labels["q2"].short_answer == "25.0 millimetres"
    assert labels["q3"].verdict == "not_specified" and labels["q3"].rule_ids == []  # "none" = empty set
    assert problems == []
    _, bad = parse_sheet("## q1 · tier 2\n- verdict: maybe\n- short_answer:\n- rule_ids:\n\n## zz · t\n- verdict: allowed\n", QS)
    assert any("not one of" in p for p in bad) and any("unknown question id" in p for p in bad)
    _, bad = parse_sheet("## q1 · tier 2\n- verdict: allowed\n", QS)
    assert any("field line" in p for p in bad)


def test_import_is_separate_idempotent_and_never_touches_gold_or_status(tmp_path: Path) -> None:
    f = tmp_path / "q.jsonl"
    f.write_text("".join(q.model_dump_json() + "\n" for q in QS))
    before = {q.id: q.model_dump(exclude={"labels"}) for q in QS}
    labels, _ = parse_sheet(FILLED, QS)
    assert add_labels(f, labels, "gustav") == 3
    assert add_labels(f, labels, "gustav") == 3  # re-import replaces the entry, never duplicates it
    out = load_questions([f])
    assert {q.id: q.model_dump(exclude={"labels"}) for q in out} == before  # gold, source, status unchanged
    assert [len(q.labels) for q in out] == [1, 1, 1, 0] and all(q.status == "draft" for q in out)
    assert out[0].labels[0].by == "gustav" and out[0].labels[0].rule_ids == ["A 1.1.1", "EV 1.1.1"]


def test_agreement_report(tmp_path: Path) -> None:
    f = tmp_path / "q.jsonl"
    f.write_text("".join(q.model_dump_json() + "\n" for q in QS))
    filled = FILLED.replace("verdict: `allowed`", "verdict: not_allowed").replace(
        "## q4 · tier 2\n- verdict:\n", "## q4 · tier 2\n- verdict: not_allowed\n")
    labels, _ = parse_sheet(filled, QS)
    add_labels(f, labels, "gustav")
    a = agreement(load_questions([f]), "gustav")
    assert a.n_questions == 4
    assert sorted(a.verdict_pairs) == [("q1", "allowed", "not_allowed"), ("q3", "not_specified", "not_specified"),
                                       ("q4", "not_allowed", "not_allowed")]
    assert a.tier1 == [("q2", "25 mm", "25.0 millimetres", True)]  # normalised exact match
    text = render_agreement(a)
    assert "2/3 agree" in text and "q1: draft `allowed`, gustav `not_allowed`" in text
    assert "1/1 agree" in text and "q1: draft-only -, gustav-only ['EV 1.1.1']" in text
    assert "mean Jaccard" in text


def test_cohen_kappa() -> None:
    perfect = [("a", "x", "x"), ("b", "y", "y")]
    assert cohen_kappa(perfect) == pytest.approx(1.0)
    assert cohen_kappa([("a", "x", "y"), ("b", "y", "x")]) == pytest.approx(-1.0)
    assert cohen_kappa([("a", "x", "x")]) is None  # chance agreement is 1: undefined
    assert cohen_kappa([]) is None


# ------------------------------------------------------------------------------------- scenario completeness check
def test_blind_sheet_has_the_scenario_check_for_tiers_2_to_4_only(index: RuleIndex) -> None:
    from scrutineer.eval.labels import SCENARIO_CHECK

    sheet = render_blind_sheet(QS, index.con)
    assert SCENARIO_CHECK == "Is any fact needed for the verdict missing from the scenario?" and SCENARIO_CHECK in sheet
    assert sheet.count("- missing_fact:") == 3  # q1 (tier 2), q3 (tier 3), q4 (tier 2); not the tier-1 lookup q2
    assert "- missing_fact:" not in sheet.split("## q2")[1].split("## q3")[0]
    assert "must be\n  fixed or dropped" in sheet


CHECKED = """\
## q1 · tier 2
- verdict: allowed
- short_answer:
- rule_ids: A 1.1.1
- missing_fact: no

## q2 · tier 1
- verdict:
- short_answer: 25 mm
- rule_ids: A 1.1.3

## q3 · tier 3
- verdict: not_specified
- short_answer:
- rule_ids: none
- missing_fact: Which coolant is used.

## q4 · tier 2
- verdict:
- short_answer:
- rule_ids:
- missing_fact: the vehicle class
"""


def test_missing_fact_is_parsed_stored_and_reported(tmp_path: Path) -> None:
    labels, problems = parse_sheet(CHECKED, QS)
    assert problems == []
    assert labels["q1"].missing_fact == "none"  # "no" means nothing is missing
    assert labels["q2"].missing_fact is None  # tier 1 has no such field
    assert labels["q3"].missing_fact == "Which coolant is used."
    assert labels["q4"].verdict is None and labels["q4"].missing_fact == "the vehicle class"  # only the check answered
    legacy, _ = parse_sheet(FILLED, QS)  # sheets made before the check existed still parse
    assert legacy["q1"].missing_fact is None
    f = tmp_path / "q.jsonl"
    f.write_text("".join(q.model_dump_json() + "\n" for q in QS))
    add_labels(f, labels, "gustav")
    out = {q.id: q for q in load_questions([f])}
    assert out["q3"].labels[0].missing_fact == "Which coolant is used." and out["q1"].labels[0].missing_fact == "none"
    a = agreement(list(out.values()), "gustav")
    assert a.gaps_checked == 3 and a.gaps == [("q3", "Which coolant is used."), ("q4", "the vehicle class")]
    text = render_agreement(a)
    assert "Scenario completeness: 3 checked, 2 flagged" in text and "- q3: missing Which coolant is used." in text
    assert "q4" not in [p[0] for p in a.verdict_pairs]  # no verdict given: not part of the verdict agreement


def test_question_sheet_for_the_labeler_has_no_hints(index: RuleIndex) -> None:
    from scrutineer.eval.labels import render_question_sheet

    sheet = render_question_sheet(QS[0], index.con, lambda q: ["EV 1.1.1"])
    assert "Question q1?" in sheet and "Some scenario." in sheet and "**A 1.1.1**" in sheet and "**EV 1.1.1**" in sheet
    low = sheet.lower()
    for hint in ("draft", "gold", "verdict", "claude_draft", "benchmark", "review", "- missing_fact", "Your labels".lower()):
        assert hint not in low, hint
    assert "SECRET-ANSWER" not in sheet  # the gold answer is never shown
