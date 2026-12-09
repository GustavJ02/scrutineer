"""Regression tests for the places where mypy found a possible None / wrong-type value. None of them misbehaved in
the flows that exist today (see the notes), but each guard is now explicit and pinned here."""

from __future__ import annotations

import pytest
from fakes import submit
from test_orchestrator import CFG, PAR, ByAgentLLM, spec_get

import scrutineer.agents.orchestrator as orch
from scrutineer.agents.answer import Answer
from scrutineer.agents.orchestrator import build_merge_prompt
from scrutineer.agents.systems import System, build_review_prompt
from scrutineer.eval.aggregate import _across
from scrutineer.eval.metrics import _score_verification, Score
from scrutineer.eval.benchmark import Question
from scrutineer.retrieval.index import RuleIndex
from scrutineer.verdicts import Verdict


def test_review_and_merge_prompts_survive_an_answer_without_a_verdict() -> None:
    no_verdict = Answer(None, "nothing here", [], "", relevant_rules_found=True)  # not producible today; guarded anyway
    assert "- verdict: (none)" in build_review_prompt("Q?", None, no_verdict, "", [], [])
    text = build_merge_prompt("Q?", None, {"reason": "r"}, {"T": no_verdict}, "", [])
    assert "- verdict: (none)" in text


def test_orchestrator_hands_the_merger_the_rule_text_string_in_parallel_mode(
    index: RuleIndex, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The name ``pool`` used to be both the thread-pool executor and the rule-text string in run_orchestrator. It
    never reached the merger prompt as an executor (the executor is only live inside its ``with`` block), but the
    types are now separate and this pins what the merger receives."""
    seen: list[object] = []
    real = orch.build_merge_prompt

    def spy(question, scenario, routing, reports, pool, missing):  # type: ignore[no-untyped-def]
        seen.append(pool)
        return real(question, scenario, routing, reports, pool, missing)

    monkeypatch.setattr(orch, "build_merge_prompt", spy)
    llm = ByAgentLLM({
        "router": [("", [routing_call(["EV", "A"])])],
        "specialist:A": [spec_get("A 1.1.1", "ga"), ("", [submit("allowed", ["A 1.1.1"], "sa")])],
        "specialist:EV": [spec_get("EV 1.1.1", "ge"), ("", [submit("not_allowed", ["EV 1.1.1"], "se")])],
        "merger": [("", [submit("not_allowed", ["EV 1.1.1"], "sm")])],
    }, delay=0.05)
    System(PAR, llm, index).answer("Is it?", None)
    assert len(seen) == 1 and isinstance(seen[0], str) and "[A 1.1.1]" in seen[0] and "[EV 1.1.1]" in seen[0]


def routing_call(parts: list[str]):  # type: ignore[no-untyped-def]
    from fakes import routing

    return routing(parts)


def test_across_skips_repeats_where_a_metric_is_undefined() -> None:
    out = _across([{"m": 1.0, "n": None}, {"m": None, "n": None}, {"m": 3.0, "n": None}])
    assert out["m"]["mean"] == 2.0 and out["m"]["n_repeats"] == 2 and out["n"]["mean"] is None


def test_initial_scoring_of_a_failed_first_answer_is_wrong_not_a_crash() -> None:
    q = Question(id="q", tier=1, question="?", gold_verdict=None, gold_answer="25 mm", gold_rule_ids=["A 1.1.1"],
                 source="claude_draft")
    s = Score(id="q", tier=1, repeat=1, failed=False, format_error=False, api_error=False, stop="submitted",
              step_limit_forced=False, verdict_pred=None, verdict_gold="not_applicable", verdict_correct=False,
              cited=[], has_citation=False, n_hallucinated_ids=0)
    _score_verification(s, q, {"decision": "skipped", "reason": None, "revision_attempted": False,
                               "revision_failed": False, "verdict_changed": False, "initial_answer": None})
    assert s.initial_em is False and s.verdict_initial is None and s.initial_verdict_correct is False
    ok = {"verdict": Verdict.NOT_APPLICABLE.value, "answer": "a", "cited_rule_ids": [], "short_answer": "25 mm"}
    _score_verification(s, q, {"decision": "accept", "reason": "ok", "revision_attempted": False,
                               "revision_failed": False, "verdict_changed": False, "initial_answer": ok})
    assert s.initial_em is True and s.verdict_initial == "not_applicable"
