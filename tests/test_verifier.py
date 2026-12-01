from __future__ import annotations

import pytest
from fakes import FakeLLM, review, submit

from scrutineer.agents.systems import System, SystemConfig, load_prompt, resume_messages
from scrutineer.eval.aggregate import metrics_for, render_table, summarise
from scrutineer.eval.benchmark import Question
from scrutineer.eval.metrics import score_run
from scrutineer.llm.base import AssistantMessage, Pricing, ToolCall, ToolResult, UserMessage
from scrutineer.retrieval.index import RuleIndex
from scrutineer.verdicts import DEFINITIONS, Verdict

CFG = SystemConfig(name="sv", type="single_verifier", prompt="single.md", verifier_prompt="verifier.md",
                   max_steps=3, verifier_max_steps=3, revision_max_steps=3)


def q(verdict: str = "not_allowed", gold: list[str] | None = None, tier: int = 2) -> Question:
    return Question(id="q", tier=tier, question="Is it?", gold_verdict=verdict if tier > 1 else None,  # type: ignore[arg-type]
                    gold_answer="25 mm" if tier == 1 else "x", gold_rule_ids=gold or ["A 1.1.1"], source="claude_draft")


def run(index: RuleIndex, script: list, **kw: object):  # type: ignore[no-untyped-def]
    llm = FakeLLM(script)
    return llm, System(CFG, llm, index, **kw).answer("Is it?", None)  # type: ignore[arg-type]


def test_accept_keeps_the_answer_and_gives_the_verifier_the_cited_and_cross_referenced_rules(index: RuleIndex) -> None:
    llm, res = run(index, [("", [submit("allowed", ["A 1.1.1", "Z 9.9.9", "A 1.1"], "s")]), ("", [review("accept", "fine")])])
    v = res.verification
    assert v is not None and v["decision"] == "accept" and not v["revision_attempted"] and not v["verdict_changed"]
    assert res.run.answer.verdict == Verdict.ALLOWED and res.run.stop == "submitted"
    system, msgs, tools = llm.calls[1]  # the verifier call
    assert tools == ["get_rule", "follow_refs", "submit_review"]  # no search_rules
    prompt = msgs[0].content  # type: ignore[union-attr]
    assert "verdict: allowed" in prompt and "short_answer: (empty)" in prompt
    assert "[A 1.1.1]" in prompt and "[A 1.1.2]" in prompt and "[EV 1.1.1]" in prompt  # cited rule + its references
    assert "do not exist in the rulebook: Z 9.9.9" in prompt and "sections or chapters" in prompt and "A 1.1" in prompt
    assert v["missing_cited_ids"] == ["Z 9.9.9"] and v["section_cited_ids"] == ["A 1.1"]
    assert Verdict.NOT_SPECIFIED.value in system and DEFINITIONS[Verdict.NOT_SPECIFIED] in system


def test_reject_then_revise_changes_the_verdict_and_resumes_correctly(index: RuleIndex) -> None:
    first = ("", [ToolCall("t1", "search_rules", {"query": "glued"}), submit("allowed", ["A 1.1.1"], "s1")])
    llm, res = run(index, [first, ("", [review("reject", "A 1.1.1 says otherwise", "r1")]),
                           ("", [submit("not_allowed", ["A 1.1.1"], "s2")])])
    v = res.verification
    assert v["decision"] == "reject" and v["revision_attempted"] and v["verdict_changed"] and not v["revision_failed"]
    assert res.run.answer.verdict == Verdict.NOT_ALLOWED and v["initial_answer"]["verdict"] == "allowed"
    _, msgs, tools = llm.calls[2]  # the revision call: same tools as the agent, tool_use blocks all answered
    assert tools == ["search_rules", "get_rule", "follow_refs", "submit_answer"]
    results = {m.tool_call_id: m for m in msgs if isinstance(m, ToolResult)}
    assert set(results) == {"t1", "s1"}  # every tool_use of the rejected turn has a result
    assert "A 1.1.1 says otherwise" in results["s1"].content and results["t1"].is_error
    assert isinstance(msgs[-1], ToolResult) and isinstance(msgs[-2], ToolResult)
    # tokens per agent add up to the totals; labels per step
    assert set(res.agent_usage or {}) == {"agent", "verifier", "revision"}
    assert sum(u.output_tokens for u in res.agent_usage.values()) == res.run.usage.output_tokens == 15  # type: ignore[union-attr]
    assert [s.agent for s in res.run.steps] == ["agent", "verifier", "revision"]
    assert res.retrieved_ids == []  # the answering agent only; the verifier's rules are logged separately
    assert "A 1.1.1" in v["verifier_seen"]


def test_reject_after_text_fallback_sends_feedback_as_a_user_message(index: RuleIndex) -> None:
    text = '{"verdict":"allowed","answer":"a","short_answer":"","cited_rule_ids":["A 1.1.1"]}'
    llm, res = run(index, [(text, []), ("", [review("reject", "no")]), ("", [submit("not_allowed", [], "s2")])])
    assert res.run.answer.verdict == Verdict.NOT_ALLOWED
    _, msgs, _ = llm.calls[2]
    assert isinstance(msgs[-1], UserMessage) and "rejected" in msgs[-1].content and res.verification["initial_stop"] == "text_fallback"


def test_resume_messages_answers_every_tool_use() -> None:
    msgs = resume_messages(
        [UserMessage("q"), AssistantMessage("", [ToolCall("a", "get_rule", {}), ToolCall("b", "submit_answer", {})])], "FEEDBACK")
    assert [m.tool_call_id for m in msgs if isinstance(m, ToolResult)] == ["a", "b"]
    assert msgs[-1].content == "FEEDBACK" and not msgs[-1].is_error and msgs[-2].is_error  # type: ignore[union-attr]


def test_verifier_failure_keeps_the_original_and_is_excluded_from_interventions(index: RuleIndex) -> None:
    _, res = run(index, [("", [submit("allowed", ["A 1.1.1"])]), ("junk", []), ("still junk", [])])
    v = res.verification
    assert v["decision"] == "error" and not v["revision_attempted"] and res.run.answer.verdict == Verdict.ALLOWED
    s = score_run(q("allowed"), res, repeat=1, wall_s=0.1, pricing=Pricing(), known_rule_ids=index.rule_set, static_recall={})
    assert s.verifier_decision == "error" and s.verdict_correct and s.verdict_changed is False


def test_skipped_when_the_first_answer_failed(index: RuleIndex) -> None:
    llm, res = run(index, [("nonsense", []), ("still nonsense", [])])
    assert res.verification["decision"] == "skipped" and res.run.answer is None and len(llm.calls) == 2
    s = score_run(q(), res, repeat=1, wall_s=0.1, pricing=Pricing(), known_rule_ids=set(), static_recall={})
    assert s.failed and s.initial_verdict_correct is False and s.verifier_decision == "skipped"


def test_failed_revision_keeps_the_original(index: RuleIndex) -> None:
    _, res = run(index, [("", [submit("allowed", ["A 1.1.1"])]), ("", [review("reject", "no")]), ("x", []), ("y", [])])
    v = res.verification
    assert v["revision_attempted"] and v["revision_failed"] and not v["verdict_changed"]
    assert res.run.answer.verdict == Verdict.ALLOWED and res.run.stop == "submitted"


def test_debug_force_reject_skips_the_verifier_call_and_never_reverifies(index: RuleIndex) -> None:
    llm, res = run(index, [("", [submit("allowed", ["A 1.1.1"])]), ("", [submit("allowed", ["A 1.1.1"], "s2")])],
                   debug_force_reject="forced")
    assert len(llm.calls) == 2 and res.verification["decision"] == "reject" and not res.verification["verdict_changed"]
    assert res.agent_usage["verifier"].output_tokens == 0  # type: ignore[index]


def test_verifier_may_not_have_search_and_needs_a_prompt(index: RuleIndex) -> None:
    with pytest.raises(ValueError, match="search_rules"):
        System(CFG.model_copy(update={"verifier_tools": ["search_rules", "get_rule"]}), FakeLLM([]), index)
    with pytest.raises(ValueError, match="verifier_prompt"):
        System(CFG.model_copy(update={"verifier_prompt": None}), FakeLLM([]), index)


def test_verifier_prompt_uses_the_shared_definitions() -> None:
    text = " ".join(load_prompt("verifier.md").split())
    assert "{{" not in text and DEFINITIONS[Verdict.NOT_SPECIFIED] in text
    for v in Verdict:
        assert f'"{v.value}": {DEFINITIONS[v]}' in text
    assert "Do not reject over wording" in text and "name the rule id" in text.replace("which rule id(s)", "name the rule id")


def test_scores_fixed_and_broke_and_initial_vs_final(index: RuleIndex) -> None:
    gold = q("not_allowed")
    fixed = run(index, [("", [submit("allowed")]), ("", [review("reject", "r")]), ("", [submit("not_allowed", ["EV 1.1.1"], "s2")])])[1]
    broke = run(index, [("", [submit("not_allowed")]), ("", [review("reject", "r")]), ("", [submit("allowed", [], "s2")])])[1]
    s_fixed = score_run(gold, fixed, repeat=1, wall_s=1, pricing=Pricing(), known_rule_ids=index.rule_set, static_recall={})
    s_broke = score_run(gold, broke, repeat=1, wall_s=1, pricing=Pricing(), known_rule_ids=index.rule_set, static_recall={})
    assert (s_fixed.initial_verdict_correct, s_fixed.verdict_correct, s_fixed.verdict_changed) == (False, True, True)
    assert (s_broke.initial_verdict_correct, s_broke.verdict_correct, s_broke.verdict_changed) == (True, False, True)
    assert s_fixed.initial_strict_recall == 1.0 and s_fixed.strict_recall == 0.0  # the revision dropped the citation
    assert s_fixed.agent_output_tokens + s_fixed.verifier_output_tokens + s_fixed.revision_output_tokens == s_fixed.output_tokens

    def rec(s: object, tier: int = 2) -> dict[str, object]:
        d = s.to_dict()  # type: ignore[attr-defined]
        d["tier"] = tier
        return d

    accepted = run(index, [("", [submit("not_allowed")]), ("", [review("accept")])])[1]
    s_acc = score_run(gold, accepted, repeat=1, wall_s=1, pricing=Pricing(), known_rule_ids=index.rule_set, static_recall={})
    m = metrics_for([rec(s_fixed), rec(s_broke), rec(s_acc)])
    assert m["intervention_rate"] == pytest.approx(2 / 3) and m["verdict_changed_rate"] == pytest.approx(2 / 3)
    assert m["intervention_fixed_rate"] == 0.5 and m["intervention_broke_rate"] == 0.5
    assert m["net_fixes_per_verified_t2_4"] == 0.0 and m["interventions_t2_4"] == 2.0
    assert m["initial_verdict_accuracy"] == pytest.approx(2 / 3) and m["verdict_accuracy"] == pytest.approx(2 / 3)
    assert m["verifier_input_tokens_per_q"] is not None and m["verifier_error_rate"] == 0.0
    text = render_table({"sv": summarise([rec(s_fixed), rec(s_broke), rec(s_acc)], True)})
    assert "intervention_rate" in text and "revision_input_tokens_per_q" in text


def test_non_verifier_metrics_are_undefined_and_rows_hidden(index: RuleIndex) -> None:
    llm = FakeLLM([("", [submit("allowed")])])
    res = System(SystemConfig(name="s", type="single", prompt="single.md"), llm, index).answer("Q", None)
    s = score_run(q("allowed"), res, repeat=1, wall_s=1, pricing=Pricing(), known_rule_ids=set(), static_recall={})
    d = s.to_dict()
    d["tier"] = 2
    assert s.verifier_decision is None and s.agent_output_tokens == s.output_tokens and s.verifier_output_tokens == 0
    m = metrics_for([d])
    assert m["intervention_rate"] is None and m["initial_verdict_accuracy"] is None
    assert "intervention_rate" not in render_table({"s": summarise([d], True)})


def test_tier1_exact_match_fixed_and_broke(index: RuleIndex) -> None:
    t1 = q(tier=1)
    ok = ToolCall("s", "submit_answer", {"verdict": "not_applicable", "answer": "25 mm", "short_answer": "25 mm", "cited_rule_ids": []})
    bad = ToolCall("s2", "submit_answer", {"verdict": "not_applicable", "answer": "30 mm", "short_answer": "30 mm", "cited_rule_ids": []})
    res = run(index, [("", [bad]), ("", [review("reject", "r")]), ("", [ok])])[1]
    s = score_run(t1, res, repeat=1, wall_s=1, pricing=Pricing(), known_rule_ids=set(), static_recall={})
    assert s.initial_em is False and s.em is True
    d = s.to_dict()
    assert metrics_for([d])["tier1_em_fixed_rate"] == 1.0 and metrics_for([d])["tier1_em_broke_rate"] == 0.0
