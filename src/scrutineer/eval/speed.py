"""Speed and token summary of a (small) run, for calibrating the estimates on a machine nobody has measured yet.

From the saved traces: tokens per question (thinking included), calls per question, wall time per question, and, by least squares over
every LLM call, ``latency = prompt_tokens / prefill_speed + output_tokens / decode_speed + overhead``. The fit separates the prompt
processing speed from the decode speed, which the estimates need separately (agent prompts are long and the replies short).
"""

from __future__ import annotations

import json
import statistics as st
from pathlib import Path
from typing import Any

import numpy as np


def fit_speeds(calls: list[tuple[int, int, float]]) -> dict[str, float] | None:
    """(prompt tokens, output tokens, seconds) per call -> prefill tok/s, decode tok/s, fixed overhead s. None if the fit is unusable."""
    if len(calls) < 8:
        return None
    a = np.array([[i, o, 1.0] for i, o, _ in calls], dtype=float)
    y = np.array([t for _, _, t in calls], dtype=float)
    (per_in, per_out, overhead), *_ = np.linalg.lstsq(a, y, rcond=None)
    if per_in <= 0 or per_out <= 0:
        return None
    return {"prefill_tok_s": 1.0 / per_in, "decode_tok_s": 1.0 / per_out, "overhead_s": float(overhead)}


def summarise_run(run: Path) -> dict[str, Any]:
    results = [json.loads(line) for line in (run / "results.jsonl").read_text().splitlines() if line.strip()]
    traces = [json.loads(line) for line in (run / "traces.jsonl").read_text().splitlines() if line.strip()]
    calls = [(s["usage"]["input_tokens"], s["usage"]["output_tokens"], s["latency_s"]) for t in traces for s in t["steps"]]
    n = len(results)
    out: dict[str, Any] = {
        "questions": n, "api_errors": sum(r["api_error"] for r in results), "format_errors": sum(r["format_error"] for r in results),
        "forced_step_limit": sum(r["step_limit_forced"] for r in results),
        "context_errors": sum(1 for t in traces if "context" in (t.get("error") or "").lower()),
        "wall_s_per_question": st.mean(r["latency_s"] for r in results) if n else None,
        "calls_per_question": st.mean(r["llm_calls"] for r in results) if n else None,
        "input_tokens_per_question": st.mean(r["input_tokens"] for r in results) if n else None,
        "output_tokens_per_question": st.mean(r["output_tokens"] for r in results) if n else None,
        "llm_calls": len(calls), "fit": fit_speeds(calls),
        "overall_output_tok_s": (sum(o for _, o, _ in calls) / sum(t for _, _, t in calls)) if calls else None,
        "per_question": [{"id": r["id"], "tier": r["tier"], "wall_s": round(r["latency_s"], 1), "calls": r["llm_calls"],
                          "in": r["input_tokens"], "out": r["output_tokens"], "stop": r["stop"]} for r in results],
    }
    return out
