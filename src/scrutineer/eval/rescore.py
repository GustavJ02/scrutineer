"""Recompute a finished run's results from its saved traces, without calling any model.

Everything the scorer needs is in the run directory (see ``eval/runner.py``): the answers and what each setup logged, the
tokens and latencies, the retriever's stored top-20 per question and the index's rule ids. What can change afterwards is
the *benchmark*: a gold verdict, gold answer, gold rule ids or the changelog flags that were corrected. Rescoring applies the
corrected benchmark to the saved answers and writes ``results.<tag>.jsonl`` and ``summary.<tag>.json`` next to the
originals, which are never modified.

One thing a rescore cannot fix: a question whose *text* changed. The model answered the old wording, so those questions are
excluded (and listed in ``rescore.<tag>.json``): they must be run again. A question that is no longer in the benchmark is
dropped, a new one has no answers and is simply absent.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from ..agents.answer import Answer
from ..agents.loop import AgentRun, Step
from ..agents.systems import RunResult, format_question
from ..llm.base import Pricing, Usage
from ..retrieval.index import recall_from_ranking
from ..verdicts import Verdict
from .aggregate import summarise
from .benchmark import Question, load_questions
from .metrics import STATIC_KS, score_run


def _usage(d: dict[str, Any]) -> Usage:
    return Usage(d.get("input_tokens", d.get("input", 0)), d.get("output_tokens", d.get("output", 0)),
                 d.get("cache_read_tokens", d.get("cache_read", 0)), d.get("cache_write_tokens", d.get("cache_write", 0)))


def answer_from_dict(d: dict[str, Any] | None) -> Answer | None:
    if not d:
        return None
    verdict = d.get("verdict")
    return Answer(Verdict(verdict) if verdict else None, d["answer"], list(d["cited_rule_ids"]), d.get("short_answer", ""),
                  d.get("relevant_rules_found", True))


def result_from_trace(trace: dict[str, Any]) -> RunResult:
    """The ``RunResult`` that produced this trace line, rebuilt from what the trace saved."""
    steps = [Step(s["index"], s["text"], s["tool_calls"], s["tool_results"], _usage(s["usage"]), s["latency_s"], s["stop_reason"],
                  s["model"], s.get("request_id"), s["params"], s.get("content_blocks"), s.get("agent", "agent")) for s in trace["steps"]]
    meta = trace["run"]
    usage = Usage()
    for s in steps:
        usage.add(s.usage)
    run = AgentRun(answer=answer_from_dict(trace.get("answer")), format_error=bool(meta["format_error"]), error=trace.get("error"),
                   stop=trace["stop"], steps=steps, usage=usage, llm_latency_s=sum(s.latency_s for s in steps),
                   models=[s.model for s in steps], step_limit_forced=bool(meta["step_limit_forced"]),
                   invalid_submits=int(meta["invalid_submits"]), tool_rounds=int(meta["tool_rounds"]))
    agent_usage = {k: _usage(v) for k, v in trace["tokens_by_agent"].items()} or None
    return RunResult(run, list(trace["retrieved_ids"]), list(trace["tool_log"]), bool(meta["has_retrieval"]), trace.get("verification"),
                     agent_usage, trace.get("orchestration"), trace.get("consistency"))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rescore_run(run_dir: Path, *, benchmark: list[Path] | None = None, tag: str = "rescored") -> dict[str, Any]:
    """Rescore ``run_dir`` against ``benchmark`` (default: the questions as they were at run time). Returns the provenance."""
    cfg = json.loads((run_dir / "config.resolved.json").read_text())
    if int(cfg.get("trace_schema", 1)) < 2:
        raise ValueError(f"{run_dir.name} was made before runs saved full traces (trace_schema {cfg.get('trace_schema', 1)}); it cannot be rescored")
    snapshot = load_questions([run_dir / "questions.snapshot.jsonl"])
    current: dict[str, Question] = {q.id: q for q in (load_questions(benchmark) if benchmark else snapshot)}
    as_run = {q.id: q for q in snapshot}
    rankings: dict[str, list[str]] = json.loads((run_dir / "static_rankings.json").read_text())
    known = set(json.loads((run_dir / "known_rule_ids.json").read_text()))
    pricing = Pricing(**cfg["model"]["pricing"])
    records: list[dict[str, Any]] = []
    excluded: dict[str, list[str]] = {"question_removed": [], "question_text_changed": [], "no_ranking": []}
    for line in (run_dir / "traces.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        trace = json.loads(line)
        q = current.get(trace["id"])
        if q is None:
            excluded["question_removed"].append(trace["id"])
            continue
        if format_question(q.question, q.scenario) != trace["user_prompt"]:  # the model saw other words than the question now has
            excluded["question_text_changed"].append(trace["id"])
            continue
        if trace["id"] not in rankings:
            excluded["no_ranking"].append(trace["id"])
            continue
        static = recall_from_ranking(rankings[trace["id"]], q.gold_rule_ids, STATIC_KS)
        score = score_run(q, result_from_trace(trace), repeat=trace["repeat"], wall_s=trace["wall_s"], pricing=pricing,
                          known_rule_ids=known, static_recall=static)
        records.append(score.to_dict())
    # (rows keep the trace order, which is the order of the original results.jsonl)
    (run_dir / f"results.{tag}.jsonl").write_text("".join(json.dumps(r, default=str, ensure_ascii=False) + "\n" for r in records))
    (run_dir / f"questions.{tag}.jsonl").write_text("".join(  # the benchmark the new results are scored against
        json.dumps({**json.loads(q.model_dump_json()), "split": q.effective_split}, ensure_ascii=False) + "\n"
        for q in current.values()))
    summary = summarise(records, bool(cfg["model"].get("pricing_verified"))) if records else {}
    (run_dir / f"summary.{tag}.json").write_text(json.dumps(summary, indent=2))
    changed_gold = sorted(i for i, q in current.items() if i in as_run and _gold(q) != _gold(as_run[i]))
    info = {
        "tag": tag, "run": run_dir.name, "config_hash": cfg["config_hash"], "records": len(records),
        "benchmark": [str(p) for p in benchmark] if benchmark else "snapshot",
        "benchmark_sha256": {str(p): _sha(p) for p in (benchmark or [])},
        "questions_with_changed_gold_since_the_run": changed_gold, "excluded": excluded,
    }
    (run_dir / f"rescore.{tag}.json").write_text(json.dumps(info, indent=2))
    return info


def _gold(q: Question) -> dict[str, Any]:
    """The fields the scorer reads."""
    return {"verdict": q.gold_verdict, "answer": q.gold_answer, "accepted": q.accepted_answers, "rules": q.gold_rule_ids, "tier": q.tier}
