from __future__ import annotations

import pytest
from fakes import FakeLLM, found_nothing, routing, submit

from scrutineer.agents.routing import PART_ORDER, parse_routing, routing_from_text
from scrutineer.agents.systems import System, SystemConfig, load_prompt
from scrutineer.eval.aggregate import metrics_for, render_table, summarise
from scrutineer.eval.benchmark import Question
from scrutineer.eval.metrics import score_run
from scrutineer.llm.base import Pricing, ToolCall, ToolResult
from scrutineer.retrieval.index import RuleIndex
from scrutineer.retrieval.tools import RuleTools
from scrutineer.verdicts import DEFINITIONS, Verdict

CFG = SystemConfig(name="so", type="single_orchestrator", prompt="specialist.md", orchestrator_prompt="orchestrator.md",
                   merger_prompt="merger.md", max_steps=3, max_parts=2,
                   parallel_specialists=False)  # scripted fakes need a fixed call order; see the concurrency tests


def q(gold: list[str], verdict: str = "allowed") -> Question:
    return Question(id="q", tier=2, question="Is it?", gold_verdict=verdict, gold_answer="x",  # type: ignore[arg-type]
                    gold_rule_ids=gold, source="claude_draft")


def spec_get(rid: str, cid: str) -> tuple[str, list[ToolCall]]:
    return "", [ToolCall(cid, "get_rule", {"rule_id": rid})]


def go(index: RuleIndex, script: list, cfg: SystemConfig = CFG):  # type: ignore[no-untyped-def]
    llm = FakeLLM(script)
    return llm, System(cfg, llm, index).answer("Is it?", "A scenario.")


def test_parse_routing() -> None:
    r = parse_routing({"parts": ["ev", "A", "EV"], "reason": " why "})
    assert r is not None and r.parts == ["EV", "A"] and r.reason == "why"
    assert parse_routing({"parts": [], "reason": "x"}) is None and parse_routing({"parts": ["Q"], "reason": "x"}) is None
    assert parse_routing({"parts": "T", "reason": "x"}) is None
    assert routing_from_text('ok {"parts": ["T"], "reason": "r"}').parts == ["T"]  # type: ignore[union-attr]


def test_search_is_restricted_to_the_part_but_get_rule_and_follow_refs_cross_parts(index: RuleIndex) -> None:
    assert {h.id.split(" ")[0] for h in index.search("glued cells rule", 10, part="EV")} == {"EV"}
    assert {h.id.split(" ")[0] for h in index.search("glued cells rule", 10, part="A")} == {"A"}
    assert [h.id for h in index.search("see EV 1.1.1 glued", 3, part="A")] != ["EV 1.1.1"]  # exact id outside part dropped
    assert all(h.id.startswith("A ") for h in index.search("see EV 1.1.1 glued", 3, part="A"))
    t = RuleTools(index, part="A")
    search_spec = next(s for s in t.specs() if s.name == "search_rules")
    assert "Restricted to part A" in search_spec.description
    assert "Restricted" not in next(s for s in RuleTools(index).specs() if s.name == "search_rules").description
    text, err = t.execute("search_rules", {"query": "glued cells"})
    assert not err and "[EV " not in text and "[A 1." in text
    text, err = t.execute("get_rule", {"rule_id": "EV 1.1.1"})  # cross-part read works
    assert not err and "Cells are glued" in text
    text, _ = t.execute("follow_refs", {"rule_id": "A 1.1.1"})
    assert "[EV 1.1.1]" in text  # follow_refs crosses parts


def test_route_specialists_merge_and_logging(index: RuleIndex) -> None:
    script = [
        ("", [routing(["EV", "A"], "electric and admin")]),                                  # router
        spec_get("A 1.1.1", "g1"), ("", [submit("allowed", ["A 1.1.1"], "sa")]),             # specialist A
        spec_get("EV 1.1.1", "g2"), ("", [submit("not_allowed", ["EV 1.1.1", "Z 9.9.9"], "se")]),  # specialist EV
        ("", [submit("not_allowed", ["EV 1.1.1"], "sm")]),                                   # merger
    ]
    llm, res = go(index, script)
    o = res.orchestration
    assert o is not None and o["routing"]["parts"] == ["A", "EV"] and o["routing"]["reason"] == "electric and admin"
    assert not o["routing"]["routing_failed"] and o["specialists_failed"] == []
    assert res.run.answer.verdict == Verdict.NOT_ALLOWED and res.run.stop == "submitted"
    tools = [c[2] for c in llm.calls]
    assert tools[0] == ["submit_routing"] and tools[-1] == ["submit_answer"]  # router and merger have no retrieval tools
    assert tools[1] == ["search_rules", "get_rule", "follow_refs", "submit_answer"] == tools[3]
    assert "Restricted to part A" in next(s for s in llm.specs[1] if s.name == "search_rules").description
    assert "Restricted to part EV" in next(s for s in llm.specs[3] if s.name == "search_rules").description
    assert "specialist for part A" in llm.calls[1][0] and "specialist for part EV" in llm.calls[3][0]
    merge_prompt = llm.calls[-1][1][0].content  # the merger sees reports and cited rule text, not traces
    assert "Specialist A:" in merge_prompt and "Specialist EV:" in merge_prompt and "electric and admin" in merge_prompt
    assert "Cells are glued" in merge_prompt and "[A 1.1.1]" in merge_prompt and "do not exist in the rulebook: Z 9.9.9" in merge_prompt
    assert "get_rule" not in merge_prompt and len(llm.calls[-1][1]) == 1
    assert [s.agent for s in res.run.steps] == ["router", "specialist:A", "specialist:A", "specialist:EV", "specialist:EV", "merger"]
    assert set(res.agent_usage or {}) == {"router", "specialist:A", "specialist:EV", "merger"}
    assert sum(u.output_tokens for u in res.agent_usage.values()) == res.run.usage.output_tokens == 30  # type: ignore[union-attr]
    assert res.retrieved_ids == ["A 1.1.1", "EV 1.1.1"] and res.has_retrieval  # union over the specialists
    assert {e["agent"] for e in res.tool_log} == {"specialist:A", "specialist:EV"}
    assert o["specialists"]["EV"]["answer"]["verdict"] == "not_allowed" and o["specialists"]["A"]["retrieved_ids"] == ["A 1.1.1"]


def test_truncation_flag_and_pass_through_option(index: RuleIndex) -> None:
    script = [("", [routing(["T", "EV", "A"])]), ("", [submit("allowed", ["A 1.1.1"], "s1")]),
              ("", [submit("allowed", ["EV 1.1.1"], "s2")]), ("", [submit("allowed", [], "sm")])]
    _, res = go(index, script)
    r = res.orchestration["routing"]  # type: ignore[index]
    assert r["parts"] == ["A", "T"]  # canonical order, cut to max_parts=2
    assert r["routing_truncated"] and len(r["parts"]) == 2 and r["requested_parts"] == ["T", "EV", "A"]
    cfg = CFG.model_copy(update={"skip_merge_when_single": True})
    llm, res = go(index, [("", [routing(["EV"])]), ("", [submit("allowed", ["EV 1.1.1"], "s1")])], cfg)
    assert len(llm.calls) == 2 and res.orchestration["merge"]["skipped"] and res.run.answer.cited_rule_ids == ["EV 1.1.1"]  # type: ignore[index]
    assert "merger" not in (res.agent_usage or {})


def test_routing_failure_consults_every_part(index: RuleIndex) -> None:
    script = [("not json", []), ("still not", [])]
    script += [("", [submit("not_specified", [], f"s{i}")]) for i in range(len(PART_ORDER))] + [("", [submit("not_specified", [], "m")])]
    llm, res = go(index, script)
    r = res.orchestration["routing"]  # type: ignore[index]
    assert r["routing_failed"] and r["parts"] == list(PART_ORDER) and r["reason"] is None
    assert res.run.answer.verdict == Verdict.NOT_SPECIFIED and len(llm.calls) == 2 + len(PART_ORDER) + 1
    assert "(none; routing failed)" in llm.calls[-1][1][0].content


def test_failures_are_not_hidden(index: RuleIndex) -> None:
    # every specialist fails -> no merger call, the question fails
    llm, res = go(index, [("", [routing(["A"])]), ("junk", []), ("junk", [])])
    assert res.run.answer is None and res.run.stop == "no_specialist_answer" and res.run.format_error and len(llm.calls) == 3
    assert res.orchestration["specialists_failed"] == ["A"]  # type: ignore[index]
    # the merger fails -> the question fails; the specialist's answer is NOT silently used
    _, res = go(index, [("", [routing(["A"])]), ("", [submit("allowed", ["A 1.1.1"], "s1")]), ("junk", []), ("junk", [])])
    assert res.run.answer is None and res.run.format_error and res.orchestration["merge"]["stop"] == "max_steps"  # type: ignore[index]
    s = score_run(q(["A 1.1.1"]), res, repeat=1, wall_s=1, pricing=Pricing(), known_rule_ids=index.rule_set, static_recall={})
    assert s.failed and s.format_error and s.n_parts == 1 and s.parts_selected == ["A"]


def test_routing_recall_scores_and_token_identity(index: RuleIndex) -> None:
    script = [("", [routing(["A"])]), ("", [submit("allowed", ["A 1.1.1"], "s1")]), ("", [submit("allowed", ["A 1.1.1"], "m")])]
    res = go(index, script)[1]
    both = score_run(q(["A 1.1.1", "EV 1.1.1"]), res, repeat=1, wall_s=1, pricing=Pricing(), known_rule_ids=index.rule_set, static_recall={})
    assert both.parts_selected == ["A"] and both.n_parts == 1 and both.routing_recall == 0.5 and both.routing_all_gold_parts is False
    only_a = score_run(q(["A 1.1.1", "A 1.1.2"]), res, repeat=1, wall_s=1, pricing=Pricing(), known_rule_ids=index.rule_set, static_recall={})
    assert only_a.routing_recall == 1.0 and only_a.routing_all_gold_parts is True
    no_gold = score_run(q([], "not_specified"), res, repeat=1, wall_s=1, pricing=Pricing(), known_rule_ids=index.rule_set, static_recall={})
    assert no_gold.routing_recall is None and no_gold.routing_all_gold_parts is None and no_gold.n_parts == 1
    total_out = both.router_output_tokens + both.specialist_output_tokens + both.merger_output_tokens
    assert total_out == both.output_tokens == 15 and both.agent_output_tokens == 0
    assert both.router_output_tokens == 5 and both.specialist_output_tokens == 5 and both.merger_output_tokens == 5


def test_orchestrator_aggregates_exclude_undefined_and_rows_only_for_orchestrator(index: RuleIndex) -> None:
    res = go(index, [("", [routing(["A"])]), ("", [submit("allowed", ["A 1.1.1"], "s1")]), ("", [submit("allowed", ["A 1.1.1"], "m")])])[1]
    recs = []
    for gold, verdict in ((["A 1.1.1", "EV 1.1.1"], "allowed"), (["A 1.1.1"], "allowed"), ([], "not_specified")):
        d = score_run(q(gold, verdict), res, repeat=1, wall_s=1, pricing=Pricing(), known_rule_ids=index.rule_set, static_recall={}).to_dict()
        d["tier"] = 2
        recs.append(d)
    m = metrics_for(recs)
    assert m["parts_selected_per_q"] == 1.0 and m["multi_part_rate"] == 0.0
    assert m["routing_recall"] == pytest.approx(0.75)  # (0.5 + 1.0) / 2: the empty-gold question is excluded, not 0
    assert m["routing_all_gold_parts_rate"] == 0.5 and m["routing_failed_rate"] == 0.0 and m["specialist_failure_rate"] == 0.0
    assert m["router_input_tokens_per_q"] is not None and m["intervention_rate"] is None
    table = render_table({"so": summarise(recs, True)})
    assert "routing_recall" in table and "intervention_rate" not in table


def test_all_prompts_share_the_verdict_definitions(index: RuleIndex) -> None:
    system = System(CFG, FakeLLM([]), index)
    verifier = System(SystemConfig(name="v", type="single_verifier", prompt="single.md", verifier_prompt="verifier.md"), FakeLLM([]), index)
    prompts = {"closed_book": load_prompt("closed_book.md"), "single": load_prompt("single.md"),
               "verifier": verifier.verifier_prompt, "specialist": system.specialist_prompt("EV"),
               "router": system.router_prompt, "merger": system.merger_prompt}
    for name, text in prompts.items():
        flat = " ".join((text or "").split())
        assert "{{" not in flat, name
        for v in Verdict:
            assert f'"{v.value}": {DEFINITIONS[v]}' in flat, (name, v)
        assert DEFINITIONS[Verdict.NOT_SPECIFIED] in flat
    # the merger ends with exactly the answer block of single; the specialist's adds the relevant_rules_found signal
    finish = lambda t: t[t.index("Finish by calling the submit_answer tool"):]  # noqa: E731
    assert finish(prompts["merger"]) == finish(prompts["single"])  # type: ignore[arg-type]
    spec_finish, single_finish = finish(prompts["specialist"]), finish(prompts["single"])  # type: ignore[arg-type]
    assert "- relevant_rules_found:" in spec_finish and "Use null only when relevant_rules_found is false" in spec_finish and "Required whenever relevant_rules_found is true" in spec_finish
    for bullet in ("- short_answer:", "- cited_rule_ids:"):
        assert single_finish[single_finish.index(bullet):] == spec_finish[spec_finish.index(bullet):]
    assert "part EV (" in prompts["specialist"] and "Chapters:" in (prompts["router"] or "") and "at most 2" in (prompts["router"] or "")
    # the old "submit not_specified saying 'No relevant rules in part X'" convention is gone
    assert "No relevant rules in part" not in prompts["specialist"] and "No relevant rules" not in (prompts["merger"] or "")
    assert "relevant_rules_found" in prompts["specialist"] and "relevant_rules_found: false" in (prompts["merger"] or "")
    assert "nothing to add" in (prompts["merger"] or "")


def test_orchestrator_config_validation(index: RuleIndex) -> None:
    with pytest.raises(ValueError, match="orchestrator_prompt"):
        System(CFG.model_copy(update={"orchestrator_prompt": None}), FakeLLM([]), index)
    with pytest.raises(ValueError, match="rule index"):
        System(CFG, FakeLLM([]), None)


# ----------------------------------------------------------------------------------- concurrency, timing, overlap
import threading  # noqa: E402
import time  # noqa: E402

from scrutineer.llm.base import LLM, LLMResponse, ModelConfig, Usage  # noqa: E402


class ByAgentLLM(LLM):
    """Answers by which agent is asking (found from its system prompt), so the call order does not matter.
    ``barrier`` makes every specialist wait for the others: it only passes if they really run concurrently."""

    def __init__(self, scripts: dict[str, list], delay: float = 0.0, barrier: threading.Barrier | None = None) -> None:
        super().__init__(ModelConfig(name="f", provider="anthropic", model_id="f"))
        self.scripts, self.delay, self.barrier = {k: list(v) for k, v in scripts.items()}, delay, barrier
        self.lock = threading.Lock()
        self.threads: set[int] = set()

    def complete(self, system, messages, tools):  # type: ignore[no-untyped-def]
        key = "router" if "You route questions" in system else "merger" if "You write the final answer" in system else (
            next(f"specialist:{p}" for p in PART_ORDER if f"specialist for part {p} " in system))
        if key.startswith("specialist"):
            self.threads.add(threading.get_ident())
            if self.barrier is not None and len(messages) == 1:
                self.barrier.wait(timeout=5)  # BrokenBarrierError if the specialists are not concurrent
            time.sleep(self.delay)
        with self.lock:
            text, calls = self.scripts[key].pop(0)
        return LLMResponse(text, calls, Usage(10, 5), "tool_use" if calls else "end_turn", "f", 0.01)


PAR = CFG.model_copy(update={"parallel_specialists": True})


def test_specialists_run_concurrently_and_results_keep_part_order(index: RuleIndex) -> None:
    llm = ByAgentLLM({
        "router": [("", [routing(["EV", "A"])])],
        "specialist:A": [spec_get("A 1.1.1", "ga"), ("", [submit("allowed", ["A 1.1.1"], "sa")])],
        "specialist:EV": [spec_get("EV 1.1.1", "ge"), ("", [submit("not_allowed", ["EV 1.1.1"], "se")])],
        "merger": [("", [submit("not_allowed", ["EV 1.1.1"], "sm")])],
    }, delay=0.15, barrier=threading.Barrier(2))
    res = System(PAR, llm, index).answer("Is it?", None)
    assert len(llm.threads) == 2  # two specialists, two threads
    assert res.run.answer.verdict == Verdict.NOT_ALLOWED
    # assembled in part order regardless of which finished first
    assert [s.agent for s in res.run.steps] == ["router", "specialist:A", "specialist:A", "specialist:EV", "specialist:EV", "merger"]
    assert list(res.agent_usage or {}) == ["router", "specialist:A", "specialist:EV", "merger"]
    assert res.retrieved_ids == ["A 1.1.1", "EV 1.1.1"] and [e["agent"] for e in res.tool_log] == ["specialist:A", "specialist:EV"]
    t = res.orchestration["timing"]  # type: ignore[index]
    assert t["parallel"] and t["specialists_sum_s"] > 1.4 * t["specialists_wall_s"] and t["specialists_wall_s"] >= 0.3 - 0.05
    assert all(v["wall_s"] > 0.25 for v in res.orchestration["specialists"].values())  # type: ignore[index]
    # sequential mode gives the same answer and a wall time close to the sum
    llm2 = ByAgentLLM({k: list(v) for k, v in {
        "router": [("", [routing(["EV", "A"])])],
        "specialist:A": [spec_get("A 1.1.1", "ga"), ("", [submit("allowed", ["A 1.1.1"], "sa")])],
        "specialist:EV": [spec_get("EV 1.1.1", "ge"), ("", [submit("not_allowed", ["EV 1.1.1"], "se")])],
        "merger": [("", [submit("not_allowed", ["EV 1.1.1"], "sm")])]}.items()}, delay=0.05)
    seq = System(CFG, llm2, index).answer("Is it?", None)
    assert not seq.orchestration["timing"]["parallel"]  # type: ignore[index]
    assert seq.run.answer.verdict == res.run.answer.verdict and seq.retrieved_ids == res.retrieved_ids


def test_overlap_between_specialists_retrieved_rules(index: RuleIndex) -> None:
    script = [("", [routing(["A", "EV"])]),
              spec_get("A 1.1.1", "g1"), ("", [submit("allowed", ["A 1.1.1"], "s1")]),                      # A saw: A 1.1.1
              spec_get("A 1.1.1", "g2"), spec_get("EV 1.1.1", "g3"), ("", [submit("allowed", [], "s2")]),     # EV saw: A 1.1.1, EV 1.1.1
              ("", [submit("allowed", [], "m")])]
    # the second specialist needs two tool rounds; get_rule calls are separate turns in this script
    res = go(index, script)[1]
    ov = res.orchestration["overlap"]  # type: ignore[index]
    assert ov["union"] == 2 and ov["shared_ids"] == ["A 1.1.1"]
    assert ov["share"] == pytest.approx(0.5)  # 1 of the 2 retrieved rules was retrieved by both
    assert ov["redundant_share"] == pytest.approx(1 / 3)  # 3 retrievals, 2 distinct
    s = score_run(q(["A 1.1.1"]), res, repeat=1, wall_s=1, pricing=Pricing(), known_rule_ids=index.rule_set, static_recall={})
    assert s.retrieval_overlap_share == pytest.approx(0.5) and s.redundant_retrieval_share == pytest.approx(1 / 3)
    assert s.specialists_wall_s is not None and s.specialists_sum_s is not None and s.latency_s == 1
    # a single specialist has no overlap to speak of: undefined, not 0
    one = go(index, [("", [routing(["A"])]), spec_get("A 1.1.1", "g"), ("", [submit("allowed", ["A 1.1.1"], "s")]),
                     ("", [submit("allowed", ["A 1.1.1"], "m")])])[1]
    assert one.orchestration["overlap"]["share"] is None and one.orchestration["overlap"]["redundant_share"] is None  # type: ignore[index]
    s1 = score_run(q(["A 1.1.1"]), one, repeat=1, wall_s=1, pricing=Pricing(), known_rule_ids=index.rule_set, static_recall={})
    recs = [s.to_dict(), s1.to_dict()]
    for d in recs:
        d["tier"] = 2
    m = metrics_for(recs)
    assert m["retrieval_overlap_share"] == pytest.approx(0.5)  # only the multi-specialist question counts
    assert m["redundant_retrieval_share"] == pytest.approx(1 / 3) and m["specialist_parallel_speedup"] is not None
    table = render_table({"so": summarise(recs, True)})
    assert "retrieval_overlap_share" in table and "specialists_wall_s" in table


# ------------------------------------------------------------------------------- relevant_rules_found (specialists)
from scrutineer.agents.answer import (  # noqa: E402
    SUBMIT_ANSWER,
    SUBMIT_SPECIALIST_ANSWER,
    explain_specialist_problem,
    parse_specialist_answer,
    specialist_answer_from_text,
)


def test_specialist_answer_parsing() -> None:
    ok = parse_specialist_answer({"relevant_rules_found": True, "verdict": "allowed", "answer": "a",
                                  "short_answer": "", "cited_rule_ids": ["a 1.1.1"]})
    assert ok is not None and ok.verdict == Verdict.ALLOWED and ok.relevant_rules_found and ok.cited_rule_ids == ["A 1.1.1"]
    none = parse_specialist_answer({"relevant_rules_found": False, "answer": " nothing here ", "short_answer": "",
                                    "cited_rule_ids": []})
    assert none is not None and none.verdict is None and not none.relevant_rules_found and none.answer == "nothing here"
    given = parse_specialist_answer({"relevant_rules_found": False, "verdict": "allowed", "answer": "x",
                                     "short_answer": "", "cited_rule_ids": []})
    assert given is not None and given.verdict is None  # a verdict given alongside "found nothing" is dropped
    assert parse_specialist_answer({"relevant_rules_found": True, "answer": "a", "short_answer": "", "cited_rule_ids": []}) is None
    null_found = {"relevant_rules_found": True, "verdict": None, "answer": "a", "short_answer": "", "cited_rule_ids": []}
    assert parse_specialist_answer(null_found) is None  # null is only for "found nothing"
    assert "not null" in explain_specialist_problem(null_found)
    null_nothing = parse_specialist_answer({**null_found, "relevant_rules_found": False})
    assert null_nothing is not None and null_nothing.verdict is None and not null_nothing.relevant_rules_found
    assert parse_specialist_answer({"relevant_rules_found": "no", "verdict": "allowed", "answer": "a"}) is None
    legacy = parse_specialist_answer({"verdict": "allowed", "answer": "a", "short_answer": "", "cited_rule_ids": []})
    assert legacy is not None and legacy.relevant_rules_found  # absent means found (text fallback without the flag)
    fb = specialist_answer_from_text('done {"relevant_rules_found": false, "answer": "n/a", "cited_rule_ids": []}')
    assert fb is not None and not fb.relevant_rules_found and fb.verdict is None


def test_specialist_tool_spec_makes_the_verdict_required_but_nullable() -> None:
    sp = SUBMIT_SPECIALIST_ANSWER.parameters
    assert SUBMIT_SPECIALIST_ANSWER.name == "submit_answer" and SUBMIT_SPECIALIST_ANSWER.strict
    assert sp["properties"]["relevant_rules_found"]["type"] == "boolean"
    assert {"relevant_rules_found", "verdict"} <= set(sp["required"]) and not sp["additionalProperties"]
    assert {"type": "null"} in sp["properties"]["verdict"]["anyOf"]  # nullable, so a part with nothing to say can say null
    assert set(sp["properties"]) == set(sp["required"])  # strict schema: every property required (nothing is skippable)
    assert "relevant_rules_found" not in SUBMIT_ANSWER.parameters["properties"]  # single / merger are unchanged
    assert "verdict" in SUBMIT_ANSWER.parameters["required"]


def test_found_nothing_is_a_signal_not_a_verdict_and_is_logged(index: RuleIndex) -> None:
    script = [("", [routing(["A", "EV"])]),
              spec_get("A 1.1.1", "g1"), ("", [submit("allowed", ["A 1.1.1"], "sa")]),   # specialist A found rules
              ("", [found_nothing("se", "Part EV has nothing relevant.")]),                # specialist EV did not
              ("", [submit("allowed", ["A 1.1.1"], "sm")])]
    llm, res = go(index, script)
    o = res.orchestration
    assert o is not None and o["specialists_no_relevant"] == ["EV"] and o["specialists_failed"] == []
    assert o["specialists"]["EV"]["relevant_rules_found"] is False and o["specialists"]["A"]["relevant_rules_found"] is True
    assert o["specialists"]["EV"]["answer"]["verdict"] is None  # logged as no verdict
    spec_spec = next(s for s in llm.specs[1] if s.name == "submit_answer")  # the specialists get the new variant
    assert "relevant_rules_found" in spec_spec.parameters["properties"]
    assert "relevant_rules_found" not in next(s for s in llm.specs[-1] if s.name == "submit_answer").parameters["properties"]
    merge = llm.calls[-1][1][0].content
    assert "Specialist EV: relevant_rules_found = false" in merge and "nothing to add" in merge
    assert "Specialist EV:\n- verdict" not in merge and "Part EV has nothing relevant." in merge
    assert "Specialist A:\n- verdict: allowed" in merge
    s = score_run(q(["A 1.1.1"]), res, repeat=1, wall_s=1, pricing=Pricing(), known_rule_ids=index.rule_set, static_recall={})
    assert s.n_specialists_no_relevant == 1 and s.n_parts == 2 and s.n_specialists_failed == 0 and s.verdict_correct


def test_no_relevant_rate_is_a_routing_precision_signal(index: RuleIndex) -> None:
    def rec(script: list) -> dict:  # type: ignore[type-arg]
        res = go(index, script)[1]
        d = score_run(q(["A 1.1.1"]), res, repeat=1, wall_s=1, pricing=Pricing(), known_rule_ids=index.rule_set, static_recall={}).to_dict()
        d["tier"] = 2
        return d

    one_of_two = rec([("", [routing(["A", "EV"])]), ("", [submit("allowed", ["A 1.1.1"], "s1")]), ("", [found_nothing()]),
                      ("", [submit("allowed", ["A 1.1.1"], "m")])])
    all_nothing = rec([("", [routing(["A", "EV"])]), ("", [found_nothing("a")]), ("", [found_nothing("b")]),
                       ("", [submit("allowed", [], "m")])])
    failed = rec([("", [routing(["A"])]), ("junk", []), ("junk", [])])  # the only specialist failed: not counted at all
    assert failed["n_specialists_failed"] == 1 and failed["n_specialists_no_relevant"] == 0
    m = metrics_for([one_of_two, all_nothing, failed])
    assert m["specialist_no_relevant_rate"] == pytest.approx(3 / 4)  # 3 of the 4 specialists that answered (the failed one is not counted)
    assert m["no_relevant_for_all_rate"] == pytest.approx(1 / 2)  # one of the two questions with answered specialists
    assert "specialist_no_relevant_rate" in render_table({"so": summarise([one_of_two, all_nothing], True)})
    assert all_nothing["verdict_correct"] is True  # the merger still produced the verdict


def test_merger_still_runs_when_the_only_specialist_found_nothing_even_with_skip_merge(index: RuleIndex) -> None:
    cfg = CFG.model_copy(update={"skip_merge_when_single": True})
    llm, res = go(index, [("", [routing(["A"])]), ("", [found_nothing()]), ("", [submit("not_specified", [], "m")])], cfg)
    assert len(llm.calls) == 3 and not res.orchestration["merge"]["skipped"]  # type: ignore[index]
    assert res.run.answer is not None and res.run.answer.verdict == Verdict.NOT_SPECIFIED  # the final answer has a verdict


def test_found_rules_without_a_verdict_gets_one_chance_to_correct(index: RuleIndex) -> None:
    bad = lambda cid: ToolCall(cid, "submit_answer", {"relevant_rules_found": True, "answer": "x", "short_answer": "",  # noqa: E731
                                                     "cited_rule_ids": []})
    llm, res = go(index, [("", [routing(["A"])]), ("", [bad("sb")]), ("", [submit("not_applicable", ["A 1.1.1"], "sg")]),
                          ("", [submit("not_applicable", ["A 1.1.1"], "m")])])
    assert res.orchestration["specialists_failed"] == []  # type: ignore[index]
    assert res.orchestration["specialists"]["A"]["invalid_submits"] == 1  # type: ignore[index]
    assert res.orchestration["specialists"]["A"]["relevant_rules_found"] is True  # type: ignore[index]
    feedback = next(m for m in llm.calls[2][1] if isinstance(m, ToolResult) and m.tool_call_id == "sb")
    assert feedback.is_error and "the verdict must be one of the listed values" in feedback.content and "not_applicable" in feedback.content
    # still invalid on the second try: the specialist fails (no endless retries)
    _, res = go(index, [("", [routing(["A"])]), ("", [bad("s1")]), ("", [bad("s2")])])
    assert res.orchestration["specialists_failed"] == ["A"] and res.run.answer is None  # type: ignore[index]
    assert res.orchestration["specialists"]["A"]["invalid_submits"] == 1  # type: ignore[index]
    assert res.orchestration["specialists"]["A"]["relevant_rules_found"] is None  # type: ignore[index]


def test_own_part_citation_share_per_specialist_and_pooled(index: RuleIndex) -> None:
    from scrutineer.agents.answer import Answer
    from scrutineer.agents.orchestrator import own_part_share

    assert own_part_share("A", Answer(Verdict.ALLOWED, "x", ["A 1.1.1", "EV 1.1.1"])) == 0.5
    assert own_part_share("A", Answer(Verdict.ALLOWED, "x", ["A 1.1.1"])) == 1.0
    assert own_part_share("A", Answer(Verdict.ALLOWED, "x", ["EV 1.1.1", "EV 1.1.2"])) == 0.0  # a real zero, kept
    assert own_part_share("A", Answer(Verdict.ALLOWED, "x", [])) is None  # cites nothing: undefined
    assert own_part_share("A", Answer(None, "nothing", ["A 1.1.1"], relevant_rules_found=False)) is None  # found nothing
    assert own_part_share("A", None) is None  # failed
    script = [("", [routing(["A", "EV"])]), ("", [submit("allowed", ["A 1.1.1", "EV 1.1.1"], "sa")]),
              ("", [submit("not_allowed", ["EV 1.1.1"], "se")]), ("", [submit("not_allowed", ["EV 1.1.1"], "sm")])]
    _, res = go(index, script)
    assert res.orchestration is not None
    assert res.orchestration["specialists"]["A"]["own_part_share"] == 0.5
    assert res.orchestration["specialists"]["EV"]["own_part_share"] == 1.0
    sc = score_run(q(["A 1.1.1"]), res, repeat=1, wall_s=1.0, pricing=Pricing(), known_rule_ids={"A 1.1.1", "EV 1.1.1"},
                   static_recall={5: 1.0})
    assert sorted(sc.own_part_shares or []) == [0.5, 1.0]
    m = metrics_for([sc.to_dict(), {**sc.to_dict(), "own_part_shares": [0.0]}])  # pooled over specialists: (.5+1+0)/3
    assert m["specialist_own_part_share"] == pytest.approx(0.5)
    single = {**sc.to_dict(), "n_parts": None, "own_part_shares": None}
    assert metrics_for([single])["specialist_own_part_share"] is None
    assert "specialist_own_part_share" in render_table({"o": summarise([sc.to_dict()], False)})
