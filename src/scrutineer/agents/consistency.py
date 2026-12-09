"""single_self_consistency: run the ``single`` agent k times independently and take the majority answer.

The vote knows nothing about the question's tier (that is benchmark metadata, not an input of the system under test):
  1. vote on the verdict among the samples that produced an answer (failed samples do not vote);
  2. if ``not_applicable`` wins (a value or fact question), vote again on the normalised ``short_answer`` among the
     samples that said ``not_applicable``.
Ties go to the answer whose first sample comes earliest, and the tie is logged. The final answer, citations and the
retrieved rules come from the chosen sample, the earliest one whose vote key equals the winner's. Tokens are summed
over all k samples (that is the cost of the method); latency is wall-clock, since the samples run concurrently.
If every sample fails, the question fails.
"""

from __future__ import annotations

import dataclasses
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from ..eval.normalize import normalize_answer
from ..llm.base import Usage
from ..retrieval.tools import RuleTools
from ..verdicts import Verdict
from .answer import Answer
from .loop import AgentRun, run_agent
from .systems import RunResult, System, format_question


@dataclass
class Vote:
    chosen: int | None  # index of the chosen sample (None: no sample answered)
    verdict: str | None
    short_answer: str | None  # normalised, only when the short-answer vote ran
    tie_verdict: bool
    tie_short_answer: bool
    counts: dict[str, int]  # verdict -> votes
    short_counts: dict[str, int]  # normalised short answer -> votes (empty unless not_applicable won)


def _winner(keys: list[str]) -> tuple[str, bool]:
    """The most common key; among tied keys the one that occurs first. Returns (key, tie)."""
    counts = Counter(keys)
    top = max(counts.values())
    tied = [k for k, c in counts.items() if c == top]  # Counter keeps first-occurrence order
    return tied[0], len(tied) > 1


def vote(answers: list[Answer | None]) -> Vote:
    voters = [(i, a) for i, a in enumerate(answers) if a is not None and a.verdict is not None]
    if not voters:
        return Vote(None, None, None, False, False, {}, {})
    verdict, tie_v = _winner([a.verdict.value for _, a in voters if a.verdict])
    counts = Counter(a.verdict.value for _, a in voters if a.verdict)
    in_verdict = [(i, a) for i, a in voters if a.verdict and a.verdict.value == verdict]
    if verdict != Verdict.NOT_APPLICABLE.value:
        return Vote(in_verdict[0][0], verdict, None, tie_v, False, dict(counts), {})
    short, tie_s = _winner([normalize_answer(a.short_answer) for _, a in in_verdict])
    chosen = next(i for i, a in in_verdict if normalize_answer(a.short_answer) == short)
    short_counts = Counter(normalize_answer(a.short_answer) for _, a in in_verdict)
    return Vote(chosen, verdict, short, tie_v, tie_s, dict(counts), dict(short_counts))


def run_self_consistency(sys: System, question: str, scenario: str | None) -> RunResult:
    cfg, index, llm = sys.cfg, sys.index, sys.llm
    assert index is not None
    enabled = tuple(cfg.tools or ("search_rules", "get_rule", "follow_refs"))
    k = cfg.samples

    def sample(i: int) -> tuple[AgentRun, RuleTools, float]:
        t = time.perf_counter()
        tools = RuleTools(index, enabled)
        run = run_agent(llm, sys.prompt, format_question(question, scenario), tools, cfg.max_steps, agent=f"sample:{i + 1}")
        return run, tools, time.perf_counter() - t

    t0 = time.perf_counter()
    if cfg.parallel_samples and k > 1:
        with ThreadPoolExecutor(max_workers=k) as executor:
            done = list(executor.map(sample, range(k)))  # keeps sample order
    else:
        done = [sample(i) for i in range(k)]
    wall = time.perf_counter() - t0
    runs = [d[0] for d in done]
    v = vote([r.answer for r in runs])

    usage = Usage()
    for r in runs:
        usage.add(r.usage)
    chosen = runs[v.chosen] if v.chosen is not None else None
    failed = [i for i, r in enumerate(runs) if r.answer is None]
    samples_info = []
    for i, (r, tools, elapsed) in enumerate(done):
        samples_info.append({
            "sample": i + 1, "stop": r.stop, "error": r.error, "answer": dataclasses.asdict(r.answer) if r.answer else None,
            "retrieved_ids": list(tools.seen), "step_limit_forced": r.step_limit_forced, "invalid_submits": r.invalid_submits,
            "wall_s": elapsed, "tokens": {"input": r.usage.input_tokens, "output": r.usage.output_tokens},
        })
    answered = k - len(failed)
    in_vote = [r.answer for r in runs if r.answer is not None and r.answer.verdict is not None]
    agree_verdict = sum(1 for a in in_vote if a.verdict and a.verdict.value == v.verdict) if v.verdict else 0
    if v.short_answer is not None:
        agree_key = sum(1 for a in in_vote if a.verdict and a.verdict.value == v.verdict
                        and normalize_answer(a.short_answer) == v.short_answer)
    else:
        agree_key = agree_verdict
    info: dict[str, Any] = {
        "k": k, "answered": answered, "failed_samples": [i + 1 for i in failed], "chosen_sample": None if v.chosen is None else v.chosen + 1,
        "verdict": v.verdict, "short_answer": v.short_answer, "verdict_counts": v.counts, "short_answer_counts": v.short_counts,
        "tie_verdict": v.tie_verdict, "tie_short_answer": v.tie_short_answer, "tie": v.tie_verdict or v.tie_short_answer,
        "verdict_agreement": agree_verdict / len(in_vote) if in_vote else None,
        "agreement": agree_key / len(in_vote) if in_vote else None,  # share of voters on the winning vote key
        "unanimous": bool(in_vote) and agree_key == len(in_vote) and answered == k,
        "wall_s": wall, "samples": samples_info,
    }
    if chosen is None:
        errors = [r.error for r in runs if r.error]
        combined_error = errors[0] if errors and len(errors) == k else None
        final = AgentRun(answer=None, format_error=combined_error is None, error=combined_error,
                         stop="error" if combined_error else "no_sample_answer")
    else:
        final = chosen
    combined = AgentRun(
        answer=final.answer, format_error=final.format_error and final.answer is None, error=final.error, stop=final.stop,
        steps=[st for r in runs for st in r.steps], system=sys.prompt, messages=final.messages, usage=usage,
        llm_latency_s=sum(r.llm_latency_s for r in runs), models=[m for r in runs for m in r.models],
        step_limit_forced=any(r.step_limit_forced for r in runs), tool_rounds=sum(r.tool_rounds for r in runs),
        invalid_submits=sum(r.invalid_submits for r in runs),
    )
    chosen_tools = done[v.chosen][1] if v.chosen is not None else None
    tool_log = [{**vars(e), "agent": f"sample:{i + 1}"} for i, (_, tools, _) in enumerate(done) for e in tools.log]
    return RunResult(combined, list(chosen_tools.seen) if chosen_tools else [], tool_log, True,
                     agent_usage={"agent": usage}, consistency=info,
                     agent_runs={f"sample:{i + 1}": r for i, r in enumerate(runs)})
