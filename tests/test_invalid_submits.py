from __future__ import annotations

from fakes import FakeLLM, review, routing, submit

from scrutineer.agents.systems import System, SystemConfig
from scrutineer.eval.aggregate import metrics_for, render_table, summarise
from scrutineer.eval.benchmark import Question
from scrutineer.eval.metrics import score_run
from scrutineer.llm.base import Pricing, ToolCall
from scrutineer.retrieval.index import RuleIndex

SINGLE = SystemConfig(name="s", type="single", prompt="single.md", max_steps=3)
VERIFIER = SystemConfig(name="sv", type="single_verifier", prompt="single.md", verifier_prompt="verifier.md",
                        max_steps=3, verifier_max_steps=3, revision_max_steps=3)
ORCH = SystemConfig(name="so", type="single_orchestrator", prompt="specialist.md", orchestrator_prompt="orchestrator.md",
                    merger_prompt="merger.md", max_steps=3, max_parts=2, parallel_specialists=False)

Q = Question(id="q", tier=2, question="Is it?", gold_verdict="allowed", gold_answer="x", gold_rule_ids=["A 1.1.1"],
             source="claude_draft")


def bad_answer(cid: str = "bad") -> ToolCall:
    return ToolCall(cid, "submit_answer", {"verdict": "maybe", "answer": "x", "short_answer": "", "cited_rule_ids": []})


def bad_review(cid: str = "badr") -> ToolCall:
    return ToolCall(cid, "submit_review", {"decision": "maybe", "reason": "x"})


def score(res, repeat: int = 1):  # type: ignore[no-untyped-def]
    return score_run(Q, res, repeat=repeat, wall_s=1.0, pricing=Pricing(), known_rule_ids={"A 1.1.1"}, static_recall={5: 1.0})


def test_single_counts_the_invalid_submission_and_the_score_carries_it(index: RuleIndex) -> None:
    res = System(SINGLE, FakeLLM([("", [bad_answer()]), ("", [submit("allowed", ["A 1.1.1"])])]), index).answer("Is it?", None)
    assert res.run.answer is not None and res.run.invalid_submits == 1
    assert score(res).invalid_submits == 1
    clean = System(SINGLE, FakeLLM([("", [submit("allowed", ["A 1.1.1"])])]), index).answer("Is it?", None)
    assert score(clean).invalid_submits == 0


def test_verifier_sums_invalid_submissions_over_agent_and_verifier(index: RuleIndex) -> None:
    script = [("", [bad_answer()]), ("", [submit("allowed", ["A 1.1.1"])]),      # agent: one invalid, then valid
              ("", [bad_review()]), ("", [review("accept", "fine")])]            # verifier: one invalid, then valid
    res = System(VERIFIER, FakeLLM(script), index).answer("Is it?", None)
    assert res.verification is not None and res.verification["decision"] == "accept"
    assert res.run.invalid_submits == 2 and score(res).invalid_submits == 2


def test_verifier_counts_the_revision_too(index: RuleIndex) -> None:
    script = [("", [submit("allowed", ["A 1.1.1"])]), ("", [review("reject", "wrong")]),
              ("", [bad_answer("b2")]), ("", [submit("not_allowed", ["A 1.1.1"], "s3")])]  # revision: one invalid, then valid
    res = System(VERIFIER, FakeLLM(script), index).answer("Is it?", None)
    assert res.verification is not None and res.verification["revision_attempted"]
    assert res.run.invalid_submits == 1


def test_orchestrator_sums_invalid_submissions_over_router_specialists_and_merger(index: RuleIndex) -> None:
    bad_spec = ToolCall("sb", "submit_answer", {"relevant_rules_found": True, "answer": "x", "short_answer": "",
                                                "cited_rule_ids": []})
    script = [("", [routing(["A"])]), ("", [bad_spec]), ("", [submit("allowed", ["A 1.1.1"], "sg")]),
              ("", [bad_answer("mb")]), ("", [submit("allowed", ["A 1.1.1"], "m")])]  # merger: one invalid too
    res = System(ORCH, FakeLLM(script), index).answer("Is it?", None)
    assert res.orchestration is not None and res.orchestration["specialists"]["A"]["invalid_submits"] == 1
    assert res.run.invalid_submits == 2 and score(res).invalid_submits == 2


def test_rate_is_per_question_and_reported_in_the_table(index: RuleIndex) -> None:
    dirty = score(System(SINGLE, FakeLLM([("", [bad_answer()]), ("", [submit("allowed", ["A 1.1.1"])])]), index).answer("Is it?", None))
    clean = score(System(SINGLE, FakeLLM([("", [submit("allowed", ["A 1.1.1"])])]), index).answer("Is it?", None))
    m = metrics_for([dirty.to_dict(), clean.to_dict()])
    assert m["invalid_submit_rate"] == 0.5 and m["invalid_submits_per_q"] == 0.5
    old = {k: v for k, v in clean.to_dict().items() if k != "invalid_submits"}  # a record from before the field existed
    assert metrics_for([old])["invalid_submit_rate"] is None  # left out, not counted as zero
    assert "invalid_submit_rate" in render_table({"x": summarise([dirty.to_dict(), clean.to_dict()], False)})
