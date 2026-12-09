from __future__ import annotations

import threading
import time

import pytest
from fakes import FakeLLM, submit

from scrutineer.agents.answer import Answer
from scrutineer.agents.consistency import vote
from scrutineer.agents.systems import System, SystemConfig
from scrutineer.eval.aggregate import metrics_for, render_table, summarise
from scrutineer.eval.benchmark import Question
from scrutineer.eval.metrics import score_run
from scrutineer.eval.runner import ExperimentConfig, peak_simultaneous_calls
from scrutineer.llm.base import LLM, LLMResponse, ModelConfig, Pricing, ToolCall, Usage
from scrutineer.retrieval.index import RuleIndex
from scrutineer.verdicts import Verdict

SEQ = SystemConfig(name="sc", type="single_self_consistency", prompt="single.md", max_steps=3, samples=3, parallel_samples=False)


def ans(verdict: str, short: str = "", ids: list[str] | None = None) -> Answer:
    return Answer(Verdict(verdict), "a", ids or [], short)


def sub(verdict: str, short: str = "", ids: list[str] | None = None, cid: str = "s") -> tuple[str, list[ToolCall]]:
    return "", [ToolCall(cid, "submit_answer", {"verdict": verdict, "answer": "a", "short_answer": short, "cited_rule_ids": ids or ["A 1.1.1"]})]


def test_majority_verdict_and_the_earliest_sample_with_it_is_chosen() -> None:
    v = vote([ans("allowed"), ans("not_allowed"), ans("not_allowed")])
    assert v.verdict == "not_allowed" and v.chosen == 1 and not v.tie_verdict and v.counts == {"allowed": 1, "not_allowed": 2}


def test_a_verdict_tie_takes_the_first_sample_among_the_tied_answers_and_is_logged() -> None:
    v = vote([ans("not_specified"), ans("allowed"), ans("allowed"), ans("not_specified")])
    assert v.tie_verdict and v.verdict == "not_specified" and v.chosen == 0  # the tied answer that occurs first
    v = vote([ans("allowed"), ans("not_allowed"), ans("not_specified")])  # a three-way tie
    assert v.tie_verdict and v.verdict == "allowed" and v.chosen == 0


def test_not_applicable_triggers_a_vote_on_the_normalised_short_answer() -> None:
    v = vote([ans("not_applicable", "25 mm"), ans("not_applicable", "30 mm"), ans("not_applicable", "25.0 millimeters")])
    assert v.verdict == "not_applicable" and v.short_answer == "25 mm" and v.chosen == 0 and not v.tie_short_answer
    assert v.short_counts == {"25 mm": 2, "30 mm": 1}
    v = vote([ans("not_applicable", "30 mm"), ans("not_applicable", "25 mm")])  # tie: the first sample's answer
    assert v.tie_short_answer and v.short_answer == "30 mm" and v.chosen == 0
    mixed = vote([ans("allowed"), ans("not_applicable", "25 mm"), ans("not_applicable", "25 mm")])  # verdict vote decides first
    assert mixed.verdict == "not_applicable" and mixed.chosen == 1
    other = vote([ans("not_allowed", "25 mm"), ans("not_allowed", "30 mm"), ans("allowed")])  # short answers only for not_applicable
    assert other.verdict == "not_allowed" and other.short_answer is None and other.chosen == 0


def test_failed_samples_do_not_vote_and_all_failed_means_no_answer() -> None:
    v = vote([None, ans("allowed"), None])
    assert v.chosen == 1 and v.verdict == "allowed" and not v.tie_verdict
    none = vote([None, None])
    assert none.chosen is None and none.verdict is None
    assert vote([]).chosen is None


def test_the_system_runs_k_samples_votes_and_scores_the_chosen_one(index: RuleIndex) -> None:
    script = [sub("allowed", "", ["A 1.1.1"], "a"), sub("not_allowed", "", ["EV 1.1.1"], "b"), sub("not_allowed", "", ["EV 1.1.1", "A 1.1.2"], "c")]
    llm = FakeLLM(script)
    res = System(SEQ, llm, index).answer("Is it?", None)
    c = res.consistency
    assert c is not None and c["k"] == 3 and c["verdict"] == "not_allowed" and c["chosen_sample"] == 2
    assert res.run.answer is not None and res.run.answer.cited_rule_ids == ["EV 1.1.1"]  # citations of the chosen sample
    assert c["verdict_counts"] == {"allowed": 1, "not_allowed": 2} and not c["tie"] and not c["unanimous"]
    assert c["agreement"] == pytest.approx(2 / 3) and c["verdict_agreement"] == pytest.approx(2 / 3)
    assert [s["answer"]["verdict"] for s in c["samples"]] == ["allowed", "not_allowed", "not_allowed"]
    assert res.run.usage.input_tokens == 30 and res.run.usage.output_tokens == 15  # summed over the 3 samples
    assert [s.agent for s in res.run.steps] == ["sample:1", "sample:2", "sample:3"]
    assert res.agent_usage is not None and res.agent_usage["agent"].output_tokens == 15
    assert res.has_retrieval and res.run.stop == "submitted"


def test_retrieved_ids_come_from_the_chosen_sample_only(index: RuleIndex) -> None:
    get = lambda rid, cid: ("", [ToolCall(cid, "get_rule", {"rule_id": rid})])  # noqa: E731
    script = [get("A 1.1.1", "g1"), sub("allowed", "", ["A 1.1.1"], "a"),
              get("EV 1.1.1", "g2"), sub("not_allowed", "", ["EV 1.1.1"], "b"),
              get("EV 1.1.1", "g3"), sub("not_allowed", "", ["EV 1.1.1"], "c")]
    res = System(SEQ, FakeLLM(script), index).answer("Is it?", None)
    assert res.retrieved_ids == ["EV 1.1.1"] and res.run.tool_rounds == 3
    assert {e["agent"] for e in res.tool_log} == {"sample:1", "sample:2", "sample:3"}  # all samples are logged


def test_tier1_style_vote_uses_the_short_answer_without_knowing_the_tier(index: RuleIndex) -> None:
    script = [sub("not_applicable", "25 mm", None, "a"), sub("not_applicable", "30 mm", None, "b"), sub("not_applicable", "25.0 mm", None, "c")]
    res = System(SEQ, FakeLLM(script), index).answer("How thick?", None)
    c = res.consistency
    assert c is not None and c["short_answer"] == "25 mm" and c["agreement"] == pytest.approx(2 / 3) and c["verdict_agreement"] == 1.0
    assert res.run.answer is not None and res.run.answer.short_answer == "25 mm"


def test_a_failed_sample_is_excluded_from_the_vote_and_logged(index: RuleIndex) -> None:
    bad = ("", [ToolCall("x", "submit_answer", {"verdict": "maybe", "answer": "a", "short_answer": "", "cited_rule_ids": []})])
    script = [sub("allowed", "", None, "a"), bad, bad, sub("allowed", "", None, "c")]  # sample 2 fails (invalid twice)
    res = System(SEQ, FakeLLM(script), index).answer("Is it?", None)
    c = res.consistency
    assert c is not None and c["failed_samples"] == [2] and c["answered"] == 2 and c["verdict"] == "allowed"
    assert c["agreement"] == 1.0 and not c["unanimous"] and res.run.answer is not None
    assert res.run.invalid_submits == 1  # carried through the combined run


def test_all_samples_failing_fails_the_question(index: RuleIndex) -> None:
    bad = ("", [ToolCall("x", "submit_answer", {"verdict": "maybe", "answer": "a", "short_answer": "", "cited_rule_ids": []})])
    res = System(SEQ, FakeLLM([bad, bad] * 3), index).answer("Is it?", None)
    assert res.run.answer is None and res.run.format_error and res.run.stop == "no_sample_answer"
    assert res.consistency is not None and res.consistency["chosen_sample"] is None and res.consistency["agreement"] is None
    q = Question(id="q", tier=2, question="?", gold_verdict="allowed", gold_answer="x", gold_rule_ids=["A 1.1.1"], source="claude_draft")
    sc = score_run(q, res, repeat=1, wall_s=1.0, pricing=Pricing(), known_rule_ids=set(), static_recall={5: 1.0})
    assert sc.failed and not sc.verdict_correct and sc.sc_agreement is None and sc.sc_failed_samples == 3


class SlowLLM(LLM):
    """Thread-safe fake: every call sleeps and answers with a verdict taken from a shared list (order depends on the threads)."""

    def __init__(self, verdicts: list[str]) -> None:
        super().__init__(ModelConfig(name="f", provider="anthropic", model_id="f"))
        self.verdicts, self.lock, self.threads = list(verdicts), threading.Lock(), set()

    def complete(self, system, messages, tools):  # type: ignore[no-untyped-def]
        time.sleep(0.15)
        with self.lock:
            self.threads.add(threading.get_ident())
            v = self.verdicts.pop(0)
        call = ToolCall("s", "submit_answer", {"verdict": v, "answer": "a", "short_answer": "", "cited_rule_ids": ["A 1.1.1"]})
        return LLMResponse("", [call], Usage(10, 5), "tool_use", "f", 0.15)


def test_samples_run_concurrently_and_the_result_does_not_depend_on_thread_order(index: RuleIndex) -> None:
    llm = SlowLLM(["allowed", "not_allowed", "allowed"])
    cfg = SEQ.model_copy(update={"parallel_samples": True})
    t = time.perf_counter()
    res = System(cfg, llm, index).answer("Is it?", None)
    assert time.perf_counter() - t < 0.4 and len(llm.threads) == 3  # 3 x 0.15 s in parallel, not in sequence
    assert res.consistency is not None and res.consistency["verdict"] == "allowed" and res.run.usage.input_tokens == 30


def test_metrics_agreement_tie_rate_and_table_rows(index: RuleIndex) -> None:
    q = Question(id="q", tier=2, question="?", gold_verdict="allowed", gold_answer="x", gold_rule_ids=["A 1.1.1"], source="claude_draft")
    def run(verdicts: list[str]) -> dict:  # type: ignore[type-arg]
        res = System(SEQ, FakeLLM([sub(v, "", None, f"s{i}") for i, v in enumerate(verdicts)]), index).answer("?", None)
        return score_run(q, res, repeat=1, wall_s=1.0, pricing=Pricing(), known_rule_ids={"A 1.1.1"}, static_recall={5: 1.0}).to_dict()
    unanimous, majority, tie = run(["allowed"] * 3), run(["allowed", "allowed", "not_allowed"]), run(["allowed", "not_allowed", "not_specified"])
    m = metrics_for([unanimous, majority, tie])
    assert m["sc_unanimous_rate"] == pytest.approx(1 / 3) and m["sc_tie_rate"] == pytest.approx(1 / 3)
    assert m["sc_agreement"] == pytest.approx((1 + 2 / 3 + 1 / 3) / 3) and m["sc_failed_sample_rate"] == 0.0
    assert tie["verdict_correct"] and not majority["sc_tie"] and tie["sc_tie"]  # the tie went to the first sample ("allowed")
    table = render_table({"sc": summarise([unanimous, majority, tie], False)})
    assert "sc_agreement" in table and "sc_tie_rate" in table
    assert metrics_for([{**unanimous, "sc_samples": None}])["sc_agreement"] is None  # other setups: undefined, no rows
    assert "sc_agreement" not in render_table({"s": summarise([{**unanimous, "sc_samples": None, "sc_agreement": None}], False)})


def test_peak_simultaneous_calls_counts_the_parallel_samples() -> None:
    exp = ExperimentConfig(name="e", model="claude-haiku-5-5", system="single_self_consistency", benchmark=["benchmark/questions/seed.jsonl"],
                           concurrency=2)
    assert peak_simultaneous_calls(exp) == 6  # 2 questions x 3 samples
    seq = exp.model_copy(update={"overrides": {"system": {"parallel_samples": False}}})
    assert peak_simultaneous_calls(seq) == 2
