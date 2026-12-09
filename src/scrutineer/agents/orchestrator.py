"""single_orchestrator: route to rulebook parts, one specialist per part, merge.

1. The router (no tools) reads the question and picks one or more parts with a short reason (``submit_routing``).
   If it fails, every part is consulted (flagged ``routing_failed``); if it picks more than ``max_parts`` the
   list is truncated (flagged ``routing_truncated``).
2. One specialist per part runs the same loop as ``single``. Its ``search_rules`` only searches its part;
   ``get_rule`` and ``follow_refs`` work across parts. Specialists run one after another.
   With ``parallel_specialists`` (the default) the specialists of a question run concurrently in threads; results
   are assembled in part order, so traces and totals do not depend on which finishes first.
3. The merger (no tools) gets the question, the routing, each specialist's report and the text of the rules they
   cited (never their traces) and submits the final answer. A merger failure is a failure of the question.

Timing (``orchestration["timing"]``) is wall-clock: the router, the specialist phase and the merger, plus the sum of
the individual specialist times (what a sequential run would have taken). ``llm_latency_s`` in the scores stays the
sum over LLM calls and exceeds wall time when specialists overlap.
Overlap (``orchestration["overlap"]``): rules returned to more than one specialist.
"""

from __future__ import annotations

import dataclasses
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from ..llm.base import Usage
from ..retrieval.tools import RuleTools
from .answer import (
    SUBMIT_SPECIALIST_ANSWER,
    Answer,
    explain_specialist_problem,
    parse_specialist_answer,
    specialist_answer_from_text,
)
from .loop import ANSWER_CHANNEL, AgentRun, Channel, run_agent
from .routing import PART_ORDER, SUBMIT_ROUTING, Routing, parse_routing, routing_from_text
from .systems import RunResult, System, format_question

SPECIALIST_CHANNEL = Channel(SUBMIT_SPECIALIST_ANSWER, parse_specialist_answer, specialist_answer_from_text,
                             "Please submit your final answer now by calling submit_answer.", explain_specialist_problem)
ROUTING_CHANNEL = Channel(SUBMIT_ROUTING, parse_routing, routing_from_text,
                          "Please submit your routing now by calling submit_routing.")


def build_merge_prompt(question: str, scenario: str | None, routing: dict[str, Any],
                       reports: dict[str, Answer | None], pool: str, missing: list[str]) -> str:
    parts = [format_question(question, scenario), "",
             f"Parts consulted: {', '.join(reports)}. Router's reason: {routing['reason'] or '(none; routing failed)'}", ""]
    for part, ans in reports.items():
        if ans is None:
            parts += [f"Specialist {part}: failed to produce an answer.", ""]
            continue
        if not ans.relevant_rules_found:
            parts += [f"Specialist {part}: relevant_rules_found = false (this part has nothing to add; no verdict).",
                      f"- note: {ans.answer}", ""]
            continue
        parts += [f"Specialist {part}:", f"- verdict: {ans.verdict.value if ans.verdict else '(none)'}", f"- answer: {ans.answer}",
                  f"- short_answer: {ans.short_answer or '(empty)'}",
                  f"- cited_rule_ids: {', '.join(ans.cited_rule_ids) or '(none)'}", ""]
    parts += ["Text of the cited rules:", "", pool or "(no rule was cited)"]
    if missing:
        parts += ["", f"Cited ids that do not exist in the rulebook: {', '.join(missing)}"]
    return "\n".join(parts)


def own_part_share(part: str, ans: Answer | None) -> float | None:
    """Share of a specialist's cited rules that lie in its own part (the part is the id prefix, ``EV`` in ``EV 5.2.2``).
    Undefined (None) for a specialist that failed, found nothing relevant, or cited nothing: a low value then means
    the specialist worked mostly from other parts' rules, a sign of needless or wrong routing. Unlike
    ``specialist_no_relevant_rate`` it also catches a specialist that found something, but elsewhere."""
    if ans is None or not ans.relevant_rules_found or not ans.cited_rule_ids:
        return None
    return sum(1 for c in ans.cited_rule_ids if c.split(" ")[0] == part) / len(ans.cited_rule_ids)


def _usage_sum(usages: list[Usage]) -> Usage:
    total = Usage()
    for u in usages:
        total.add(u)
    return total


def run_orchestrator(sys: System, question: str, scenario: str | None) -> RunResult:
    cfg, index, llm = sys.cfg, sys.index, sys.llm
    assert index is not None and sys.router_prompt and sys.merger_prompt
    usage: dict[str, Usage] = {}

    # 1. routing --------------------------------------------------------------------------------------
    t_router = time.perf_counter()
    router = run_agent(llm, sys.router_prompt, format_question(question, scenario), None, cfg.router_max_steps,
                       channel=ROUTING_CHANNEL, agent="router")
    router_s = time.perf_counter() - t_router
    usage["router"] = router.usage
    routing_info: dict[str, Any] = {"parts": [], "reason": None, "routing_failed": False, "routing_truncated": False,
                                    "router_stop": router.stop, "requested_parts": None}
    chosen: Routing | None = router.answer
    if chosen is None:
        routing_info.update(routing_failed=True, reason=None)
        parts = list(PART_ORDER)  # fall back to every part so that the question is still answered
    else:
        parts = [p for p in PART_ORDER if p in chosen.parts]
        routing_info.update(reason=chosen.reason, requested_parts=list(chosen.parts))
        if len(parts) > cfg.max_parts:
            parts, routing_info["routing_truncated"] = parts[: cfg.max_parts], True
    routing_info["parts"] = parts

    # 2. specialists ----------------------------------------------------------------------------------
    enabled = tuple(cfg.tools or ("search_rules", "get_rule", "follow_refs"))
    spec_runs: dict[str, AgentRun] = {}
    spec_info: dict[str, Any] = {}
    seen_by: dict[str, list[str]] = {}
    retrieved: list[str] = []
    tool_log: list[dict[str, Any]] = []

    def work(part: str) -> tuple[str, RuleTools, AgentRun, float]:
        t = time.perf_counter()
        tools = RuleTools(index, enabled, part=part)
        r = run_agent(llm, sys.specialist_prompt(part), format_question(question, scenario), tools, cfg.max_steps,
                      channel=SPECIALIST_CHANNEL, agent=f"specialist:{part}")
        return part, tools, r, time.perf_counter() - t

    t_phase = time.perf_counter()
    if cfg.parallel_specialists and len(parts) > 1:
        with ThreadPoolExecutor(max_workers=len(parts)) as executor:
            done = list(executor.map(work, parts))  # map keeps the input order
    else:
        done = [work(p) for p in parts]
    specialists_wall_s = time.perf_counter() - t_phase
    for part, tools, r, elapsed in done:
        spec_runs[part] = r
        usage[f"specialist:{part}"] = r.usage
        seen_by[part] = list(tools.seen)
        retrieved += [i for i in tools.seen if i not in retrieved]
        tool_log += [{**vars(e), "agent": f"specialist:{part}"} for e in tools.log]
        spec_info[part] = {"answer": dataclasses.asdict(r.answer) if r.answer else None, "stop": r.stop, "error": r.error,
                           "retrieved_ids": list(tools.seen), "step_limit_forced": r.step_limit_forced, "wall_s": elapsed,
                           "invalid_submits": r.invalid_submits,
                           "tokens": {"input": r.usage.input_tokens, "output": r.usage.output_tokens}}
    counts = Counter(i for ids in seen_by.values() for i in ids)
    union, total_views = len(counts), sum(counts.values())
    overlap: dict[str, Any] = {"shared_ids": sorted(i for i, c in counts.items() if c > 1), "union": union,
                               "share": None, "redundant_share": None}
    if len(parts) >= 2 and union:  # undefined for a single specialist or when nothing was retrieved
        overlap["share"] = len(overlap["shared_ids"]) / union  # rules retrieved by more than one specialist
        overlap["redundant_share"] = 1 - union / total_views  # share of all rule retrievals that were repeats
    reports: dict[str, Answer | None] = {p: r.answer for p, r in spec_runs.items()}
    answered = [p for p, a in reports.items() if a is not None]
    no_relevant = [p for p in answered if not reports[p].relevant_rules_found]  # type: ignore[union-attr]
    for p in parts:
        spec_info[p]["relevant_rules_found"] = None if reports[p] is None else reports[p].relevant_rules_found  # type: ignore[union-attr]
        spec_info[p]["own_part_share"] = own_part_share(p, reports[p])

    # 3. merge ----------------------------------------------------------------------------------------
    merger_s = 0.0
    merger: AgentRun | None = None
    merge_info: dict[str, Any] = {"skipped": False, "stop": None, "pool_ids": [], "missing_cited_ids": []}
    final: AgentRun
    if not answered:
        final = AgentRun(answer=None, stop="no_specialist_answer", format_error=True)
        errors = [r.error for r in spec_runs.values() if r.error]
        if errors and len(errors) == len(spec_runs):
            final.error, final.format_error, final.stop = errors[0], False, "error"
        merge_info["skipped"] = True
    elif cfg.skip_merge_when_single and len(answered) == 1 and not no_relevant:  # a "found nothing" report has no verdict
        final = spec_runs[answered[0]]
        merge_info.update(skipped=True, passed_through=answered[0])
    else:
        rtools = RuleTools(index, ())  # only used to render the cited rule text
        cited = [c for p in answered for c in (reports[p].cited_rule_ids if reports[p] else [])]  # type: ignore[union-attr]
        ids: list[str] = []
        missing: list[str] = []
        for cid in dict.fromkeys(cited):
            node = rtools._node(cid)
            if node is None:
                missing.append(cid)
            elif node[0] == "rule":
                ids.append(cid)
        shown = ids[: cfg.max_pool_rules]
        pool = "\n\n".join(rtools._render_rule(i) for i in shown)
        if len(ids) > len(shown):
            pool += f"\n\n[rule text capped at {cfg.max_pool_rules} rules]"
        t_merge = time.perf_counter()
        merger = run_agent(llm, sys.merger_prompt, build_merge_prompt(question, scenario, routing_info, reports, pool, missing),
                           None, cfg.merger_max_steps, channel=ANSWER_CHANNEL, agent="merger")
        merger_s = time.perf_counter() - t_merge
        usage["merger"] = merger.usage
        final = merger
        merge_info.update(stop=merger.stop, pool_ids=shown, missing_cited_ids=missing)

    runs = [router, *spec_runs.values(), *([merger] if merger else [])]
    combined = AgentRun(
        answer=final.answer, format_error=final.format_error and final.answer is None, error=final.error,
        stop=final.stop, steps=[st for r in runs for st in r.steps], system=sys.merger_prompt,
        messages=final.messages, usage=_usage_sum(list(usage.values())),
        llm_latency_s=sum(r.llm_latency_s for r in runs), models=[m for r in runs for m in r.models],
        step_limit_forced=any(r.step_limit_forced for r in spec_runs.values()),
        tool_rounds=sum(r.tool_rounds for r in spec_runs.values()),
        invalid_submits=sum(r.invalid_submits for r in runs),  # router, every specialist and the merger
    )
    timing = {"router_s": router_s, "specialists_wall_s": specialists_wall_s,
              "specialists_sum_s": sum(v["wall_s"] for v in spec_info.values()), "merger_s": merger_s,
              "parallel": bool(cfg.parallel_specialists and len(parts) > 1)}
    orchestration = {"routing": routing_info, "specialists": spec_info, "merge": merge_info, "overlap": overlap,
                     "timing": timing, "specialists_failed": [p for p in parts if p not in answered],
                     "specialists_no_relevant": no_relevant}
    agent_runs = {"router": router, **{f"specialist:{p}": r for p, r in spec_runs.items()}, **({"merger": merger} if merger else {})}
    return RunResult(combined, retrieved, tool_log, True, None, usage, orchestration, agent_runs=agent_runs)
