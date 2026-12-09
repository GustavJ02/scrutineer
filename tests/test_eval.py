from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from fakes import FakeLLM, submit

from scrutineer.agents.loop import AgentRun
from scrutineer.agents.systems import RunResult
from scrutineer.eval.aggregate import render_table, summarise
from scrutineer.eval.benchmark import Question, check, load_questions, sync
from scrutineer.eval.metrics import id_match, score_run, score_verdict
from scrutineer.eval.normalize import contains_match, exact_match, normalize_answer
from scrutineer.eval.runner import run_experiment
from scrutineer.llm.base import Pricing, ToolCall, Usage
from scrutineer.retrieval.index import RuleIndex
from scrutineer.verdicts import Verdict


def q(**kw: object) -> Question:
    base: dict[str, object] = dict(id="q1", tier=2, question="?", gold_verdict="allowed", gold_answer="yes",
                                   gold_rule_ids=["A 1.1.1"], source="claude_draft")
    return Question(**{**base, **kw})  # type: ignore[arg-type]


@pytest.mark.parametrize("pred", list(Verdict))
@pytest.mark.parametrize("gold", ["allowed", "not_allowed", "not_specified", None])
def test_scorer_handles_all_four_verdicts(pred: Verdict, gold: str | None) -> None:
    expected = Verdict.NOT_APPLICABLE if gold is None else Verdict(gold)
    assert score_verdict(pred, gold) == (pred == expected)
    assert not score_verdict(pred, gold, failed=True)  # failures are always wrong
    assert not score_verdict(None, gold)


def test_question_tier1_requires_null_verdict() -> None:
    with pytest.raises(ValueError):
        q(tier=1)  # tier 1 with a verdict
    with pytest.raises(ValueError):
        q(tier=2, gold_verdict=None)
    assert q(tier=1, gold_verdict=None).gold_rule_ids == ["A 1.1.1"]


def test_id_match_lenient_only_one_level_up() -> None:
    m = id_match(["T 11.8"], ["T 11.8.3"])
    assert m["strict_recall"] == 0.0 and m["lenient_recall"] == 1.0 and m["lenient_precision"] == 1.0
    m = id_match(["T 11"], ["T 11.8.3"])
    assert m["lenient_recall"] == 0.0 and m["lenient_precision"] == 0.0
    m = id_match(["T 11.8.3", "T 1.1"], ["T 11.8.3", "T 11.8.4"])
    assert m["strict_precision"] == 0.5 and m["strict_recall"] == 0.5
    assert id_match([], ["A 1.1.1"])["strict_precision"] is None


def test_normalize_tier1() -> None:
    assert exact_match("2.0 millimetres.", "2 mm")
    assert exact_match("11 320 mm4", "11320 mm⁴")
    assert exact_match("173 mm2", "173 mm²")
    assert exact_match("2,5 s", "2.5 s")
    assert not exact_match("100 mm", "10 mm") and not contains_match("100 mm", "10 mm")
    assert contains_match("The minimum is 25 mm.", "25 mm") and not exact_match("The minimum is 25 mm.", "25 mm")
    assert normalize_answer("  “T 3.2.1”. ") == "t 3.2.1"


def make_result(answer_calls: list[ToolCall], retrieval: bool = False, forced: bool = False) -> RunResult:
    from scrutineer.agents.answer import parse_answer

    run = AgentRun(usage=Usage(100, 20), step_limit_forced=forced)
    run.answer = parse_answer(answer_calls[0].arguments) if answer_calls else None
    run.format_error = run.answer is None
    return RunResult(run, ["A 1.1.1"] if retrieval else [], [], retrieval)


def test_score_run_fields() -> None:
    res = make_result([submit("allowed", ["a 1.1.1", "Z 9.9.9"])], retrieval=True, forced=True)
    s = score_run(q(), res, repeat=2, wall_s=1.5, pricing=Pricing(input=1.0, output=2.0),
                  known_rule_ids={"A 1.1.1"}, static_recall={5: 1.0, 10: 1.0, 20: 1.0})
    assert s.verdict_correct and s.n_hallucinated_ids == 1 and s.step_limit_forced and s.has_citation
    assert s.strict_precision == 0.5 and s.strict_recall == 1.0 and s.trajectory_recall == 1.0
    assert s.cost_usd == pytest.approx((100 * 1.0 + 20 * 2.0) / 1e6)
    bad = score_run(q(), make_result([]), repeat=1, wall_s=0.1, pricing=Pricing(), known_rule_ids=set(),
                    static_recall={})
    assert bad.failed and bad.format_error and not bad.verdict_correct and bad.trajectory_recall is None
    t1 = score_run(q(tier=1, gold_verdict=None, gold_answer="25 mm"), make_result([ToolCall("s", "submit_answer", {
        "verdict": "not_applicable", "answer": "It is 25 mm.", "short_answer": "25.0 millimetres",
        "cited_rule_ids": []})]),
        repeat=1, wall_s=0.1, pricing=Pricing(), known_rule_ids=set(), static_recall={})
    assert t1.verdict_correct and t1.em and t1.contains and not t1.has_citation
    wordy = score_run(q(tier=1, gold_verdict=None, gold_answer="25 mm"), make_result([ToolCall("s", "submit_answer", {
        "verdict": "not_applicable", "answer": "The minimum is 25 mm.", "short_answer": "",
        "cited_rule_ids": []})]),
        repeat=1, wall_s=0.1, pricing=Pricing(), known_rule_ids=set(), static_recall={})
    assert not wordy.em and wordy.contains  # no short_answer: exact match fails, contains-match is secondary


def test_summarise_failures_and_excl_failed() -> None:
    def rec(correct: bool, failed: bool, repeat: int) -> dict[str, object]:
        return dict(id="x", tier=2, repeat=repeat, failed=failed, format_error=failed, api_error=False, stop="",
                    step_limit_forced=False, verdict_correct=correct, cited=[], has_citation=False,
                    n_hallucinated_ids=0, strict_precision=None, strict_recall=0.0, lenient_precision=None,
                    lenient_recall=0.0, static_recall={}, trajectory_recall=None, em=None, contains=None,
                    input_tokens=10, output_tokens=5, llm_calls=1, tool_rounds=0, latency_s=1.0, cost_usd=0.0)

    recs = [rec(True, False, 1), rec(False, True, 1), rec(True, False, 2), rec(True, False, 2)]
    s = summarise(recs, pricing_verified=False)
    assert s["overall"]["verdict_accuracy"]["mean"] == pytest.approx((0.5 + 1.0) / 2)
    assert s["overall"]["verdict_accuracy_excl_failed"]["mean"] == 1.0
    assert s["overall"]["format_error_rate"]["mean"] == pytest.approx(0.25)
    assert "(unverified prices)" in render_table({"a": s})
    assert "unverified" not in render_table({"a": summarise(recs, pricing_verified=True)})


def test_benchmark_check_and_sync(tmp_path: Path, index: RuleIndex) -> None:
    f = tmp_path / "qs.jsonl"
    f.write_text(q(gold_rule_ids=["A 1.1.2"]).model_dump_json() + "\n"
                 + q(id="q2", gold_rule_ids=["A 1.1.3"]).model_dump_json() + "\n"
                 + q(id="q3", gold_rule_ids=["A 9.9.9"]).model_dump_json() + "\n")
    db = Path(index.con.execute("PRAGMA database_list").fetchone()[2])
    problems = check(load_questions([f]), db)
    assert any("q3" in p and "not a rule" in p for p in problems)
    assert any("q2" in p and "figure-dependent" in p for p in problems)
    assert any("q1" in p and "table" in p for p in problems)
    assert any("q1" in p and "changed flags" in p for p in problems)  # A 1.1.2 is in the changelog
    sync(f, db)
    assert load_questions([f])[0].changed_direct


def test_run_experiment_end_to_end(tmp_path: Path, index: RuleIndex) -> None:
    qs = tmp_path / "qs.jsonl"
    qs.write_text(q(gold_rule_ids=["A 1.1.1"]).model_dump_json() + "\n"
                  + q(id="q2", tier=1, gold_verdict=None, gold_answer="ok", gold_rule_ids=["A 1.1.1"]).model_dump_json() + "\n")
    exp = tmp_path / "exp.yaml"
    exp.write_text(yaml.safe_dump({"name": "t", "model": "claude-haiku-5-5", "system": "closed_book",
                                   "benchmark": [str(qs)], "repeats": 2, "concurrency": 2}))
    script = [("", [submit("allowed", ["A 1.1.1"], "s1")]), ("", [submit("not_applicable", ["A 1.1.1"], "s2")])] * 2
    llm = FakeLLM(script)
    out = run_experiment(exp, out_root=tmp_path / "runs", llm=llm, index=index, allow_unfrozen=True)
    assert out is not None
    cfg = json.loads((out / "config.resolved.json").read_text())
    assert len(cfg["config_hash"]) == 64 and "Verdict" not in cfg["system"]["prompt_text"]
    assert '"not_specified"' in cfg["system"]["prompt_text"]
    results = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
    traces = [json.loads(line) for line in (out / "traces.jsonl").read_text().splitlines()]
    assert len(results) == len(traces) == 4
    summary = json.loads((out / "summary.json").read_text())
    assert summary["n_repeats"] == 2 and summary["totals"]["output_tokens"] == 4 * 5
    assert all(r["step_limit_forced"] is False and "static_recall" in r for r in results)


def test_recall_undefined_without_gold_rules_is_excluded_not_zero() -> None:
    """A question with no gold rule ids has undefined recall; averages must skip it (the schema forbids empty
    gold, so build the question without validation)."""
    no_gold = Question.model_construct(id="n", tier=2, question="?", scenario=None, gold_verdict="allowed",
                                       gold_answer="x", gold_rule_ids=[], rulebook_version="v", changed_direct=False,
                                       changed_via_ancestor=False, source="claude_draft", labels=[], status="draft")
    res = make_result([submit("allowed", ["A 1.1.1"])], retrieval=True)
    s_none = score_run(no_gold, res, repeat=1, wall_s=0.1, pricing=Pricing(), known_rule_ids={"A 1.1.1"},
                       static_recall=index_recall_for([]))
    assert s_none.strict_recall is None and s_none.lenient_recall is None and s_none.trajectory_recall is None
    s_zero = score_run(q(gold_rule_ids=["A 1.1.2"]), res, repeat=1, wall_s=0.1, pricing=Pricing(),
                       known_rule_ids={"A 1.1.1"}, static_recall={5: 0.0, 10: 0.0, 20: 0.0})
    assert s_zero.strict_recall == 0.0  # gold exists, nothing matched: a real zero
    summary = summarise([s_none.to_dict(), s_zero.to_dict()], pricing_verified=True)
    o = summary["overall"]
    assert o["strict_recall"]["mean"] == 0.0 and o["lenient_recall"]["mean"] == 0.0
    assert o["static_recall@5"]["mean"] == 0.0 and o["static_recall@5"]["n_repeats"] == 1
    only_none = summarise([s_none.to_dict()], pricing_verified=True)["overall"]
    assert only_none["strict_recall"]["mean"] is None and only_none["static_recall@5"]["mean"] is None


def index_recall_for(gold: list[str]) -> dict[int, float]:
    """What RuleIndex.recall_at returns for empty gold: nothing (undefined)."""
    return {k: len(set() & set(gold)) / len(gold) for k in (5, 10, 20)} if gold else {}


def test_not_specified_definition_shared_by_prompt() -> None:
    from scrutineer.agents.systems import load_prompt
    from scrutineer.verdicts import DEFINITIONS

    text = DEFINITIONS[Verdict.NOT_SPECIFIED]
    assert "no rule forbids it and every applicable rule is satisfied" in DEFINITIONS[Verdict.ALLOWED]
    assert "A 3.5.1" in DEFINITIONS[Verdict.NOT_ALLOWED]
    # not_specified is only for a deferral to the Event Handbook; ambiguity, conflict and intent are decided as allowed/not_allowed
    assert "Event Handbook" in text and "A 3.1.3-3.1.4" in text and "outside the rulebook" in text
    assert "ambiguous wording, conflicting rules and questions of intent are not this case" in text
    assert "allowed or not_allowed" in text and "do not state it" in text
    for name in ("closed_book.md", "single.md"):
        assert text in load_prompt(name)


def test_empty_gold_rule_ids_only_for_not_specified() -> None:
    assert q(gold_verdict="not_specified", gold_rule_ids=[]).gold_rule_ids == []
    for verdict in ("allowed", "not_allowed"):
        with pytest.raises(ValueError, match="not_specified"):
            q(gold_verdict=verdict, gold_rule_ids=[])
    with pytest.raises(ValueError):
        q(tier=1, gold_verdict=None, gold_rule_ids=[])  # lookups always need a rule


def test_metrics_with_empty_gold_are_undefined_but_citations_still_counted(index: RuleIndex) -> None:
    m = id_match(["A 1.1.1"], [])
    assert all(v is None for v in m.values())
    ns = q(gold_verdict="not_specified", gold_rule_ids=[])
    res = make_result([submit("not_specified", ["A 1.1.1", "Z 9.9.9"])], retrieval=True)
    s = score_run(ns, res, repeat=1, wall_s=0.1, pricing=Pricing(), known_rule_ids={"A 1.1.1"}, static_recall={})
    assert s.verdict_correct and s.has_citation and s.n_hallucinated_ids == 1
    assert s.strict_precision is None and s.strict_recall is None and s.trajectory_recall is None
    assert index.recall_at("anything", []) == {}


def test_both_prompts_share_not_specified_guidance_and_differ_only_in_tool_lines() -> None:
    from scrutineer.agents.systems import load_prompt
    from scrutineer.verdicts import DEFINITIONS

    def paragraphs(name: str) -> list[str]:
        return [" ".join(p.split()) for p in load_prompt(name).split("\n\n") if p.strip()]

    cb, single = paragraphs("closed_book.md"), paragraphs("single.md")
    shared = f'Use "not_specified" when {DEFINITIONS[Verdict.NOT_SPECIFIED]}. Do not use it as a default when unsure.'
    assert all("{{" not in p for p in cb + single)

    # not_specified guidance: the same shared sentences in both; only the search advice is single-only.
    cb_ns = next(p for p in cb if p.startswith('Use "not_specified"'))
    single_ns = next(p for p in single if p.startswith('Use "not_specified"'))
    assert cb_ns == shared
    assert single_ns == shared + (" Do not use it just because a search came back empty: check the likely rules and "
                                  "their cross-references first, and cite the rules you checked.")

    # Paragraphs present in only one prompt are exactly the access/tool paragraphs.
    only_cb = [p for p in cb if p not in single]
    only_single = [p for p in single if p not in cb]
    assert [p.split()[0] for p in only_cb] == ["You", "Use"]  # intro (no rulebook access) + not_specified
    assert any("no access to the rulebook" in p for p in only_cb)
    assert [p.split()[0] for p in only_single] == ["You", "Tools:", "Work", "Use"]
    assert any(p.startswith("Tools:") and "follow_refs" in p for p in only_single)
    # Rule-id explanation (incl. the vehicle-class note) and the whole answer block are identical.
    assert any("EV ONLY" in p for p in cb) and cb[1] == single[1]
    assert cb[cb.index(cb_ns) + 1 :] == single[single.index(single_ns) + 1 :]  # the whole answer block


def test_accepted_answers_exact_match_and_validation() -> None:
    assert exact_match("0.5 in", "12.7 mm", ["0.5 in", "0.5 inch"])
    assert exact_match("12,7 millimetres", "12.7 mm", ["0.5 in"])
    assert not exact_match("13 mm", "12.7 mm", ["0.5 in"])
    assert not exact_match("", "", [""]) and not exact_match("", "12 mm", [])  # empty never matches
    assert contains_match("About 0.5 inch, i.e. thin.", "12.7 mm", ["0.5 inch"])
    qa = q(tier=1, gold_verdict=None, gold_answer="12.7 mm", accepted_answers=["0.5 in"])
    assert qa.accepted_answers == ["0.5 in"]
    with pytest.raises(ValueError, match="tier-1"):
        q(tier=2, accepted_answers=["x"])
    res = make_result([ToolCall("s", "submit_answer", {"verdict": "not_applicable", "answer": "Half an inch.",
                                                       "short_answer": "0.5 in", "cited_rule_ids": []})])
    sc = score_run(qa, res, repeat=1, wall_s=0.1, pricing=Pricing(), known_rule_ids=set(), static_recall={})
    assert sc.em and sc.contains
    plain = q(tier=1, gold_verdict=None, gold_answer="12.7 mm")
    assert not score_run(plain, res, repeat=1, wall_s=0.1, pricing=Pricing(), known_rule_ids=set(), static_recall={}).em


def test_orchestrator_experiments_default_to_a_concurrency_that_keeps_the_peak_low() -> None:
    from scrutineer.config import ROOT as REPO
    from scrutineer.config import load_yaml
    from scrutineer.eval.runner import ExperimentConfig, peak_simultaneous_calls

    for model in ("haiku", "sonnet"):
        orch = ExperimentConfig(**load_yaml(REPO / "configs" / "experiments" / f"seed_single_orchestrator_{model}.yaml"))
        plain = ExperimentConfig(**load_yaml(REPO / "configs" / "experiments" / f"seed_single_{model}.yaml"))
        assert orch.concurrency == 1 and peak_simultaneous_calls(orch) == 4  # 4 specialists at once
        assert peak_simultaneous_calls(plain) == plain.concurrency == 4  # same peak as the other setups
    over = orch.model_copy(update={"concurrency": 3})
    assert peak_simultaneous_calls(over) == 12
    seq = orch.model_copy(update={"overrides": {"system": {"parallel_specialists": False}}, "concurrency": 3})
    assert peak_simultaneous_calls(seq) == 3


def test_not_specified_recall_and_over_abstention_are_separate_per_gold_class() -> None:
    from dataclasses import replace

    from scrutineer.eval.aggregate import metrics_for
    from scrutineer.eval.metrics import Score

    base = Score(id="x", tier=2, repeat=1, failed=False, format_error=False, api_error=False, stop="submitted", step_limit_forced=False,
                 verdict_pred="allowed", verdict_gold="allowed", verdict_correct=True, cited=[], has_citation=False, n_hallucinated_ids=0)

    def rec(gold: str, pred: str | None, **kw: object) -> dict:  # type: ignore[type-arg]
        return replace(base, verdict_gold=gold, verdict_pred=pred, verdict_correct=(gold == pred), **kw).to_dict()  # type: ignore[arg-type]

    recs = [rec("not_specified", "not_specified"), rec("not_specified", "allowed"), rec("not_specified", None, failed=True),  # 1 of 3
            rec("allowed", "not_specified"), rec("not_allowed", "not_allowed"), rec("allowed", "allowed"), rec("not_allowed", "allowed"),
            replace(base, tier=1, verdict_gold="not_applicable", verdict_pred="not_applicable").to_dict()]  # tier 1 is in neither
    m = metrics_for(recs)
    assert m["recall_not_specified"] == 1 / 3  # a failed answer does not count as saying it
    assert m["abstention_rate_on_definite"] == 1 / 4  # one of the four definite-gold questions got not_specified
    assert metrics_for([rec("allowed", "allowed")])["recall_not_specified"] is None  # no such question: undefined, not 0
    assert metrics_for([rec("not_specified", "not_specified")])["abstention_rate_on_definite"] is None


def test_balanced_accuracy_is_the_mean_of_the_per_verdict_recalls() -> None:
    from dataclasses import replace

    from scrutineer.eval.aggregate import metrics_for
    from scrutineer.eval.metrics import Score

    base = Score(id="x", tier=2, repeat=1, failed=False, format_error=False, api_error=False, stop="submitted", step_limit_forced=False,
                 verdict_pred="allowed", verdict_gold="allowed", verdict_correct=True, cited=[], has_citation=False, n_hallucinated_ids=0)

    def rec(gold: str, pred: str | None, **kw: object) -> dict:  # type: ignore[type-arg]
        return replace(base, verdict_gold=gold, verdict_pred=pred, verdict_correct=(gold == pred), **kw).to_dict()  # type: ignore[arg-type]

    # allowed 4/4, not_allowed 1/2, not_specified 0/2 (one of them a failed answer): accuracy 5/8, balanced (1 + .5 + 0) / 3
    recs = [rec("allowed", "allowed")] * 4 + [rec("not_allowed", "not_allowed"), rec("not_allowed", "allowed"),
                                              rec("not_specified", "allowed"), rec("not_specified", None, failed=True)]
    m = metrics_for(recs)
    assert m["verdict_accuracy"] == 5 / 8 and m["balanced_accuracy"] == pytest.approx(0.5)
    assert (m["recall_allowed"], m["recall_not_allowed"], m["recall_not_specified"]) == (1.0, 0.5, 0.0)
    # a class with no question is left out of the mean, not counted as 0
    only_two = metrics_for([rec("allowed", "allowed"), rec("not_allowed", "allowed")])
    assert only_two["recall_not_specified"] is None and only_two["balanced_accuracy"] == pytest.approx(0.5)
    assert metrics_for([replace(base, tier=1, verdict_gold="not_applicable", verdict_pred="not_applicable").to_dict()])["balanced_accuracy"] is None
