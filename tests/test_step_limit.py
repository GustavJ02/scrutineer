"""The forced-submit (step-limit) rate stays correct after the last step stopped changing the tool list: it is set exactly
when the tool budget was spent and the agent had to be told to submit, in every setup, and it reaches results.jsonl and the
summary."""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from fakes import FakeLLM, review, routing, submit

from scrutineer.agents.loop import run_agent
from scrutineer.agents.systems import System, SystemConfig
from scrutineer.eval.aggregate import metrics_for, render_table, summarise
from scrutineer.eval.benchmark import Question
from scrutineer.eval.metrics import score_run
from scrutineer.eval.runner import run_experiment
from scrutineer.llm.base import Pricing, ToolCall, UserMessage
from scrutineer.retrieval.index import RuleIndex

SEARCH = ("", [ToolCall("c", "search_rules", {"query": "glued"})])  # a tool call: spends one step
Q = Question(id="q", tier=2, question="Is it?", gold_verdict="allowed", gold_answer="x", gold_rule_ids=["A 1.1.1"], source="claude_draft")


def sub(cid: str = "s") -> tuple[str, list[ToolCall]]:
    return ("", [submit("allowed", ["A 1.1.1"], cid)])


def cfg(type_: str = "single", **kw: object) -> SystemConfig:
    base = dict(name=type_, type=type_, prompt="single.md", max_steps=1)
    return SystemConfig(**{**base, **kw})  # type: ignore[arg-type]


def scored(res, repeat: int = 1):  # type: ignore[no-untyped-def]
    return score_run(Q, res, repeat=repeat, wall_s=1.0, pricing=Pricing(), known_rule_ids={"A 1.1.1"}, static_recall={5: 1.0})


def test_forced_exactly_when_the_tool_budget_is_spent(index: RuleIndex) -> None:
    run = System(cfg(), FakeLLM([SEARCH, sub()]), index).answer("Q", None).run  # 1 tool step, then the forced submit
    assert run.step_limit_forced and run.stop == "submitted" and run.answer is not None
    assert sum(1 for m in run.messages if isinstance(m, UserMessage) and "used all the tool steps" in m.content) == 1  # told once
    # submitting inside the budget is not forced, whether at the first step or exactly at the last allowed one
    assert not System(cfg(), FakeLLM([sub()]), index).answer("Q", None).run.step_limit_forced
    assert not System(cfg(max_steps=2), FakeLLM([SEARCH, sub()]), index).answer("Q", None).run.step_limit_forced
    assert System(cfg(max_steps=2), FakeLLM([SEARCH, SEARCH, sub()]), index).answer("Q", None).run.step_limit_forced


def test_the_flag_is_set_even_when_the_model_ignores_the_notice(index: RuleIndex) -> None:
    res = System(cfg(), FakeLLM([SEARCH, SEARCH]), index).answer("Q", None)  # keeps calling tools at the forced step
    assert res.run.step_limit_forced and res.run.stop == "max_steps" and res.run.format_error and res.run.answer is None
    assert scored(res).step_limit_forced and scored(res).failed


def test_agents_without_tools_never_count_as_forced() -> None:
    run = run_agent(FakeLLM([("thinking", []), ("still thinking", [])]), "s", "Q", None, max_steps=1)  # closed book: no tool budget
    assert not run.step_limit_forced


def test_the_flag_reaches_the_score_and_the_rate_is_per_question(index: RuleIndex) -> None:
    forced = scored(System(cfg(), FakeLLM([SEARCH, sub()]), index).answer("Q", None))
    free = scored(System(cfg(), FakeLLM([sub()]), index).answer("Q", None))
    assert forced.step_limit_forced and not free.step_limit_forced
    assert forced.to_dict()["step_limit_forced"] is True and free.to_dict()["step_limit_forced"] is False
    assert metrics_for([forced.to_dict(), free.to_dict(), free.to_dict(), free.to_dict()])["step_limit_forced_rate"] == 0.25
    assert "step_limit_forced_rate" in render_table({"x": summarise([forced.to_dict(), free.to_dict()], False)})


def test_verifier_counts_the_answering_agent_and_the_revision_but_logs_the_verifier_separately(index: RuleIndex) -> None:
    v = cfg("single_verifier", verifier_prompt="verifier.md", verifier_max_steps=3, revision_max_steps=3, max_steps=1)
    res = System(v, FakeLLM([SEARCH, sub("a"), ("", [review("accept", "ok")])]), index).answer("Q", None)  # the agent was forced
    assert res.run.step_limit_forced and res.verification is not None and not res.verification["verifier_step_limit_forced"]
    clean = System(v, FakeLLM([sub("a"), ("", [review("accept", "ok")])]), index).answer("Q", None)
    assert not clean.run.step_limit_forced
    # a forced revision counts too (it is the same agent finishing the question)
    rev = cfg("single_verifier", verifier_prompt="verifier.md", verifier_max_steps=3, revision_max_steps=1, max_steps=3)
    res = System(rev, FakeLLM([sub("a"), ("", [review("reject", "no")]), SEARCH, sub("b")]), index).answer("Q", None)
    assert res.verification is not None and res.verification["revision_attempted"] and res.run.step_limit_forced


def test_orchestrator_counts_any_forced_specialist_and_logs_which(index: RuleIndex) -> None:
    o = cfg("single_orchestrator", prompt="specialist.md", orchestrator_prompt="orchestrator.md", merger_prompt="merger.md",
            max_steps=1, max_parts=2, parallel_specialists=False)
    script = [("", [routing(["A", "EV"])]), SEARCH, sub("a"), sub("e"), sub("m")]  # specialist A forced, EV not
    res = System(o, FakeLLM(script), index).answer("Q", None)
    assert res.run.step_limit_forced and res.orchestration is not None
    flags = {p: v["step_limit_forced"] for p, v in res.orchestration["specialists"].items()}
    assert flags == {"A": True, "EV": False}
    res = System(o, FakeLLM([("", [routing(["A"])]), sub("a"), sub("m")]), index).answer("Q", None)
    assert not res.run.step_limit_forced


def test_self_consistency_counts_any_forced_sample_and_logs_which(index: RuleIndex) -> None:
    sc = cfg("single_self_consistency", samples=3, parallel_samples=False)
    res = System(sc, FakeLLM([SEARCH, sub("a"), sub("b"), sub("c")]), index).answer("Q", None)  # sample 1 forced
    assert res.run.step_limit_forced and res.consistency is not None
    assert [s["step_limit_forced"] for s in res.consistency["samples"]] == [True, False, False]
    assert not System(sc, FakeLLM([sub("a"), sub("b"), sub("c")]), index).answer("Q", None).run.step_limit_forced


def test_the_rate_survives_the_whole_runner_into_results_and_summary(tmp_path: Path, index: RuleIndex) -> None:
    qs = tmp_path / "qs.jsonl"
    qs.write_text("".join(Question(id=i, tier=2, question="Is it?", gold_verdict="allowed", gold_answer="x", gold_rule_ids=["A 1.1.1"],
                                   source="claude_draft").model_dump_json() + "\n" for i in ("q1", "q2")))
    exp = tmp_path / "exp.yaml"
    exp.write_text(yaml.safe_dump({"name": "t", "model": "claude-haiku-5-5", "system": "single", "benchmark": [str(qs)], "repeats": 2,
                                   "concurrency": 1, "overrides": {"system": {"max_steps": 1}}}))
    # per repeat: q1 spends its one tool step and is forced to submit, q2 submits at once
    script = [SEARCH, sub("a"), sub("b")] * 2
    out = run_experiment(exp, out_root=tmp_path / "runs", llm=FakeLLM(script), index=index, allow_unfrozen=True)
    assert out is not None
    results = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
    assert {(r["id"], r["repeat"]): r["step_limit_forced"] for r in results} == {("q1", 1): True, ("q2", 1): False, ("q1", 2): True, ("q2", 2): False}
    assert all(r["stop"] == "submitted" for r in results)  # a forced submit still produces a valid answer
    summary = json.loads((out / "summary.json").read_text())
    cell = summary["overall"]["step_limit_forced_rate"]
    assert cell["mean"] == 0.5 and cell["n_repeats"] == 2
