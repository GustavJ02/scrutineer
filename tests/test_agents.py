from __future__ import annotations

from scrutineer.agents.answer import answer_from_text, parse_answer
from scrutineer.agents.loop import run_agent
from scrutineer.agents.systems import System, SystemConfig
from fakes import FakeLLM, submit

from scrutineer.llm.base import ToolCall, ToolResult, UserMessage
from scrutineer.retrieval.index import RuleIndex
from scrutineer.verdicts import Verdict


def test_parse_answer_normalises_and_validates() -> None:
    a = parse_answer({"verdict": "not_applicable", "answer": " 25 mm ", "short_answer": " 25 mm ", "cited_rule_ids": ["t 3.2.1", "T 3.2.1", " "]})
    assert a is not None and a.verdict == Verdict.NOT_APPLICABLE and a.answer == "25 mm" and a.short_answer == "25 mm" and a.cited_rule_ids == ["T 3.2.1"]
    assert parse_answer({"verdict": "maybe", "answer": "x", "cited_rule_ids": []}) is None
    assert parse_answer({"verdict": "allowed", "answer": "x", "short_answer": 5, "cited_rule_ids": []}) is None
    ok = parse_answer({"verdict": "allowed", "answer": "x", "cited_rule_ids": []})  # fallback JSON may omit it
    assert ok is not None and ok.short_answer == ""


def test_answer_from_text() -> None:
    txt = 'Sure.\n{"verdict": "allowed", "answer": "yes", "cited_rule_ids": ["T 1.1.1"]} thanks'
    a = answer_from_text(txt)
    assert a is not None and a.verdict == "allowed"
    assert answer_from_text("no json here {not json}") is None


def test_closed_book_submits_directly() -> None:
    llm = FakeLLM([("", [submit()])])
    run = run_agent(llm, "sys", "Q", None, max_steps=1)
    assert run.stop == "submitted" and run.answer and run.answer.cited_rule_ids == ["A 1.1.1"]
    assert llm.seen_tools == [["submit_answer"]] and run.usage.output_tokens == 5


def test_tool_loop_then_submit(index: RuleIndex) -> None:
    llm = FakeLLM([
        ("", [ToolCall("c1", "get_rule", {"rule_id": "A 1.1.2"})]),
        ("", [submit(cid="s1")]),
    ])
    cfg = SystemConfig(name="single", type="single", prompt="single.md", max_steps=3)
    res = System(cfg, llm, index).answer("Q?", None)
    assert res.run.stop == "submitted" and res.retrieved_ids == ["A 1.1.2"]
    assert any(isinstance(m, ToolResult) and m.name == "get_rule" for m in res.run.messages)
    assert llm.seen_tools[0] == ["search_rules", "get_rule", "follow_refs", "submit_answer"]


def test_nudge_then_text_fallback_and_format_error() -> None:
    llm = FakeLLM([("thinking aloud", []), ('{"verdict":"allowed","answer":"a","cited_rule_ids":[]}', [])])
    run = run_agent(llm, "s", "Q", None, max_steps=2)
    assert run.stop == "text_fallback" and llm.seen_messages == [1, 3]
    llm = FakeLLM([("nope", []), ("still nope", [])])
    run = run_agent(llm, "s", "Q", None, max_steps=2)
    assert run.format_error and run.answer is None


def test_step_limit_keeps_the_tool_list_and_tells_the_model_to_submit(index: RuleIndex) -> None:
    cfg = SystemConfig(name="single", type="single", prompt="single.md", max_steps=1)
    llm = FakeLLM([("", [ToolCall("c1", "search_rules", {"query": "table"})]), ("", [submit()])])
    res = System(cfg, llm, index).answer("Q", "scenario")
    full = ["search_rules", "get_rule", "follow_refs", "submit_answer"]
    assert llm.seen_tools == [full, full] and res.run.stop == "submitted"  # same tools: replayed thinking blocks stay valid
    last_msgs = llm.calls[1][1]
    assert isinstance(last_msgs[-1], UserMessage) and "submit your final answer now by calling submit_answer" in last_msgs[-1].content
    assert res.run.step_limit_forced and res.run.tool_rounds == 1

    llm = FakeLLM([
        ("", [ToolCall("c1", "search_rules", {"query": "table"})]),
        ("", [ToolCall("c2", "search_rules", {"query": "again"})]),  # not executed: the step budget is spent
    ])
    res = System(cfg, llm, index).answer("Q", None)
    assert res.run.stop == "max_steps" and res.run.format_error
    assert any(isinstance(m, ToolResult) and m.is_error for m in res.run.messages)
