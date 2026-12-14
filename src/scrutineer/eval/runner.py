"""Run one experiment config over a benchmark: ``repeats`` x questions, with full traces under ``runs/``.

Run directory ``runs/<timestamp>_<name>_<hash8>/``. A run saves everything needed to recompute its results without
calling a model again (``scripts/rescore.py``), e.g. after a benchmark label is corrected:
  config.resolved.json  everything that defines the run (model, system + rendered prompt, retrieval, index
                        fingerprint, benchmark hashes, versions, git state) and ``config_hash``
  prompts.json          every distinct system prompt that was sent, by hash (the rendered text, specialist part included)
  questions.snapshot.jsonl  the exact questions of the run, gold labels as they were
  static_rankings.json  the retriever's top-20 for each question (needs no gold, so recall can be recomputed)
  known_rule_ids.json   the rule ids of the index (for the hallucinated-id check)
  traces.jsonl          one line per (question, repeat): the user prompt, every agent's full conversation (``agents``:
                        system prompt hash, every message, tool call and tool result, injected notices), every step's
                        raw response with thinking blocks, tool calls and results, tokens, latency, parameters actually
                        sent (incl. temperature_sent), answering model, and what the setup logged (verification,
                        orchestration, consistency)
  results.jsonl         per-question scores (see eval/metrics.py)
  summary.json          aggregate (mean and spread over repeats)

``config_hash`` covers model/system/prompt/retrieval/index/benchmark content and filters, not
``repeats``/``limit``/``concurrency``/``budget_usd`` or the git state (recorded separately).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import platform
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import anthropic
from pydantic import BaseModel, ConfigDict

from ..agents.loop import AgentRun
from ..agents.systems import RunResult, System, SystemConfig, format_question, usage_dict
from ..config import ROOT, canonical_hash, git_state, load_named, load_yaml
from ..env import load_dotenv
from ..llm.base import LLM, ModelConfig, build_llm
from ..retrieval.index import RuleIndex
from ..retrieval.settings import RetrievalSettings
from .aggregate import render_table, summarise
from .benchmark import Question, load_questions
from .cost import BudgetExceeded, CostTracker
from .estimate import estimate, load_profiles, render, setup_key
from .metrics import STATIC_KS, Score, score_run
from ..freeze import FREEZE_PATH, PromptsNotFrozen, check as check_freeze, git_commit, open_rules, status_dict
from ..agents.transcript import serialize_messages, sha
from ..retrieval.index import recall_from_ranking


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    stage: str | None = None  # grid pass this run belongs to (first / second ...); a label, not part of the config hash
    setup: str | None = None  # label for the report grid (default: the system name; single_high_effort is `single` + effort override)
    model: str
    system: str
    retrieval: str = "default"
    benchmark: list[str]
    statuses: list[str] | None = None  # e.g. ["verified"] for the real study; None = all
    tiers: list[int] | None = None
    limit: int | None = None
    repeats: int = 3
    concurrency: int = 4
    budget_usd: float | None = None
    overrides: dict[str, dict[str, Any]] = {}  # keys: model | system | retrieval (deep-merged into those configs)


TRACE_SCHEMA = 2  # 2: full transcripts, run flags, snapshot and rankings: the run can be rescored


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_index(settings: RetrievalSettings, db: Path) -> RuleIndex:
    from ..retrieval.embeddings import E5Embedder

    return RuleIndex(db, E5Embedder(settings), settings)


def select_questions(exp: ExperimentConfig) -> list[Question]:
    qs = load_questions([ROOT / p for p in exp.benchmark])
    if exp.statuses:
        qs = [q for q in qs if q.status in exp.statuses]
    if exp.tiers:
        qs = [q for q in qs if q.tier in exp.tiers]
    return qs[: exp.limit] if exp.limit else qs


def resolve(exp: ExperimentConfig, index: RuleIndex, system_prompt: str,
            extra_prompts: dict[str, str] | None = None) -> dict[str, Any]:
    model = ModelConfig(**load_named("models", exp.model, exp.overrides.get("model")))
    system = SystemConfig(**load_named("systems", exp.system, exp.overrides.get("system")))
    retrieval = RetrievalSettings(**load_named("retrieval", exp.retrieval, exp.overrides.get("retrieval")))
    content = {
        "model": model.model_dump(),
        "system": {**system.model_dump(), "prompt_text": system_prompt, "extra_prompt_texts": extra_prompts or {}},
        "retrieval": retrieval.model_dump(),
        "index_fingerprint": index.fingerprint(),
        "benchmark": {p: _sha(ROOT / p) for p in exp.benchmark},
        "filters": {"statuses": exp.statuses, "tiers": exp.tiers},
    }
    return {
        "experiment": exp.model_dump(),
        **content,
        "config_hash": canonical_hash(content),
        "trace_schema": TRACE_SCHEMA,
        "versions": {"python": platform.python_version(), "anthropic_sdk": anthropic.__version__},
        "git": git_state(),
    }


def peak_simultaneous_calls(exp: ExperimentConfig) -> int:
    """Questions in flight times the LLM calls one question can have in flight: an orchestrator question runs up to
    ``max_parts`` specialists at once (when they are concurrent), every other setup makes one call at a time."""
    cfg = SystemConfig(**load_named("systems", exp.system, exp.overrides.get("system")))
    per_question = 1
    if cfg.type == "single_orchestrator" and cfg.parallel_specialists:
        per_question = cfg.max_parts
    elif cfg.type == "single_self_consistency" and cfg.parallel_samples:
        per_question = cfg.samples
    return max(1, exp.concurrency) * per_question


def _failed_result(msg: str) -> RunResult:
    return RunResult(AgentRun(error=msg, stop="error"), [], [])


def run_experiment(
    exp_path: Path,
    *,
    limit: int | None = None,
    repeats: int | None = None,
    dry_run: bool = False,
    out_root: Path | None = None,
    llm: LLM | None = None,
    index: RuleIndex | None = None,
    allow_unfrozen: bool = False,
    freeze_file: Path | None = None,
) -> Path | None:
    load_dotenv(ROOT / ".env")
    exp = ExperimentConfig(**load_yaml(exp_path))
    if limit is not None:
        exp.limit = limit
    if repeats is not None:
        exp.repeats = repeats
    questions = select_questions(exp)
    n_tasks = len(questions) * exp.repeats
    peak = peak_simultaneous_calls(exp)
    if dry_run:
        plan_model = ModelConfig(**load_named("models", exp.model, exp.overrides.get("model")))
        plan_system = SystemConfig(**load_named("systems", exp.system, exp.overrides.get("system")))
        key = setup_key(exp.setup, plan_system.name, plan_model.effort)
        print(f"{exp.name}: {len(questions)} questions x {exp.repeats} repeats = {n_tasks} runs "
              f"(model {exp.model}, setup {key}); peak simultaneous API calls ~ {peak}; no API calls made")
        print(render(estimate(len(questions), exp.repeats, key, plan_system.samples, plan_model, exp.concurrency, exp.budget_usd,
                              load_profiles(model=plan_model.model_id)), key))
        db = ROOT / "data" / "rulebook.db"
        if db.exists():
            fs = check_freeze(None, open_rules(db), freeze_file or FREEZE_PATH)
            tests = sum(q.effective_split == "test" for q in questions)
            print(f"  prompt freeze: {'OK' if fs.ok else 'NOT OK'} ({fs.explain()}); {tests} of these questions are test split"
                  + ("" if fs.ok or not tests else ", so a real run would be REFUSED without --allow-unfrozen"))
        return None
    print(f"{exp.name}: peak simultaneous API calls ~ {peak} (concurrency {exp.concurrency})")

    settings = RetrievalSettings(**load_named("retrieval", exp.retrieval, exp.overrides.get("retrieval")))
    index = index or build_index(settings, ROOT / "data" / "rulebook.db")
    model_cfg = ModelConfig(**load_named("models", exp.model, exp.overrides.get("model")))
    system_cfg = SystemConfig(**load_named("systems", exp.system, exp.overrides.get("system")))
    llm = llm or build_llm(model_cfg)
    system = System(system_cfg, llm, index)
    resolved = resolve(exp, index, system.prompt, system.extra_prompts)
    # Prompt freeze: a run with test-split questions must send the frozen prompts (see freeze.py).
    includes_test = any(q.effective_split == "test" for q in questions)
    freeze = check_freeze(system, index, freeze_file or FREEZE_PATH)
    override = includes_test and not freeze.ok and allow_unfrozen
    resolved["prompt_freeze"] = {**status_dict(freeze), "required": includes_test, "allow_unfrozen": allow_unfrozen,
                                 "override_used": override, "current_commit": git_commit()}
    if includes_test and not freeze.ok:
        if not allow_unfrozen:
            raise PromptsNotFrozen(f"refusing to run test-split questions: {freeze.explain()}. Freeze the prompts with "
                                   "scripts/freeze_prompts.py, or pass --allow-unfrozen (logged in the run).")
        print(f"WARNING: running test-split questions with UNFROZEN prompts (--allow-unfrozen): {freeze.explain()}", flush=True)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = (out_root or ROOT / "runs") / f"{stamp}_{exp.name}_{resolved['config_hash'][:8]}"
    run_dir.mkdir(parents=True)
    (run_dir / "config.resolved.json").write_text(json.dumps(resolved, indent=2, default=str))

    rankings = {q.id: index.ranking(q.question + (" " + q.scenario if q.scenario else ""), max(STATIC_KS)) for q in questions}
    static = {q.id: recall_from_ranking(rankings[q.id], q.gold_rule_ids, STATIC_KS) for q in questions}
    snapshot = []
    for q in questions:
        d = json.loads(q.model_dump_json())
        d["split"] = q.effective_split  # the snapshot states the split explicitly
        snapshot.append(json.dumps(d, ensure_ascii=False))
    (run_dir / "questions.snapshot.jsonl").write_text("".join(line + "\n" for line in snapshot))
    (run_dir / "static_rankings.json").write_text(json.dumps(rankings))
    (run_dir / "known_rule_ids.json").write_text(json.dumps(sorted(index.rule_set)))
    prompts: dict[str, str] = {}
    tracker = CostTracker(model_cfg.pricing, exp.budget_usd)
    lock = threading.Lock()
    scores: list[Score] = []
    traces_f = (run_dir / "traces.jsonl").open("w")
    results_f = (run_dir / "results.jsonl").open("w")
    done = 0

    def task(q: Question, repeat: int) -> tuple[Question, int, RunResult | None, float]:
        try:
            tracker.check()
        except BudgetExceeded:
            return q, repeat, None, 0.0
        t0 = time.perf_counter()
        try:
            res = system.answer(q.question, q.scenario)
        except Exception as e:  # keep the run going; the failure is recorded as an API/runtime error
            res = _failed_result(f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}")
        wall = time.perf_counter() - t0
        tracker.add(res.run.usage)
        return q, repeat, res, wall

    tasks = [(q, r) for r in range(1, exp.repeats + 1) for q in questions]
    skipped = 0
    with ThreadPoolExecutor(max_workers=max(1, exp.concurrency)) as pool:
        futures = [pool.submit(task, q, r) for q, r in tasks]
        for fut in as_completed(futures):
            q, repeat, res, wall = fut.result()
            if res is None:
                skipped += 1
                continue
            sc = score_run(q, res, repeat=repeat, wall_s=wall, pricing=model_cfg.pricing,
                           known_rule_ids=index.rule_set, static_recall=static[q.id])
            agents = []
            for name, agent_run in (res.agent_runs or {}).items():
                digest = sha(agent_run.system)
                if digest not in prompts:
                    prompts[digest] = agent_run.system
                    (run_dir / "prompts.json").write_text(json.dumps(prompts, indent=1, ensure_ascii=False))
                agents.append({"agent": name, "system_sha": digest, "stop": agent_run.stop, "error": agent_run.error,
                               "messages": serialize_messages(agent_run.messages)})
            trace = {
                "id": q.id, "repeat": repeat, "tier": q.tier,
                "run": {"format_error": res.run.format_error, "step_limit_forced": res.run.step_limit_forced,
                        "invalid_submits": res.run.invalid_submits, "tool_rounds": res.run.tool_rounds,
                        "has_retrieval": res.has_retrieval},
                "agents": agents,
                "user_prompt": format_question(q.question, q.scenario),
                "stop": res.run.stop, "error": res.run.error, "answer": dataclasses.asdict(res.run.answer)
                if res.run.answer else None,
                "retrieved_ids": res.retrieved_ids, "tool_log": res.tool_log, "wall_s": wall,
                "verification": res.verification, "orchestration": res.orchestration, "consistency": res.consistency,
                "tokens_by_agent": {k: usage_dict(u) for k, u in (res.agent_usage or {}).items()},
                "steps": [dataclasses.asdict(s) for s in res.run.steps],
            }
            with lock:
                scores.append(sc)
                traces_f.write(json.dumps(trace, default=str, ensure_ascii=False) + "\n")
                results_f.write(json.dumps(sc.to_dict(), default=str, ensure_ascii=False) + "\n")
                traces_f.flush()
                results_f.flush()
                done += 1
                tag = "ERR" if sc.api_error else ("FMT" if sc.format_error else ("ok " if sc.verdict_correct else "bad"))
                print(f"[{done}/{n_tasks}] {q.id} r{repeat} {tag} in={sc.input_tokens} out={sc.output_tokens} "
                      f"calls={sc.llm_calls} {wall:.1f}s", flush=True)
    traces_f.close()
    results_f.close()

    records = sorted((s.to_dict() for s in scores), key=lambda r: (r["repeat"], r["id"]))
    summary = summarise(records, model_cfg.pricing_verified)
    summary["skipped_over_budget"] = skipped
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n{run_dir}\n")
    print(render_table({exp.name: summary}))
    if skipped:
        print(f"\nWARNING: {skipped} runs skipped (budget ${exp.budget_usd} reached)")
    return run_dir
