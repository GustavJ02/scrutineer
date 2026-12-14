from __future__ import annotations

import json
from pathlib import Path

import pytest

from scrutineer.eval.speed import fit_speeds, summarise_run


def test_the_fit_recovers_prefill_and_decode_speed_and_the_overhead() -> None:
    prefill, decode, overhead = 2000.0, 40.0, 0.3
    calls = [(i, o, i / prefill + o / decode + overhead) for i, o in
             [(3000, 200), (6000, 50), (9000, 400), (1500, 800), (12000, 120), (4500, 600), (800, 30), (7000, 900), (10000, 10)]]
    fit = fit_speeds(calls)
    assert fit is not None
    assert fit["prefill_tok_s"] == pytest.approx(prefill, rel=1e-6) and fit["decode_tok_s"] == pytest.approx(decode, rel=1e-6)
    assert fit["overhead_s"] == pytest.approx(overhead, abs=1e-6)
    assert fit_speeds(calls[:5]) is None  # too few calls to fit three numbers


def test_summary_of_a_run_directory(tmp_path: Path) -> None:
    res = [{"id": f"q{i}", "tier": 2, "api_error": False, "format_error": False, "step_limit_forced": False, "latency_s": 10.0 + i,
            "llm_calls": 2, "input_tokens": 5000 + i, "output_tokens": 400, "stop": "submitted"} for i in range(5)]
    (tmp_path / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in res))
    traces = [{"id": r["id"], "error": None, "steps": [
        {"usage": {"input_tokens": 3000 + 100 * k, "output_tokens": 100 * (k + 1)}, "latency_s": 1.5 + 0.5 * k + 0.01 * k * k}
        for k in range(3)]} for r in res]
    (tmp_path / "traces.jsonl").write_text("".join(json.dumps(t) + "\n" for t in traces))
    s = summarise_run(tmp_path)
    assert s["questions"] == 5 and s["wall_s_per_question"] == 12.0 and s["output_tokens_per_question"] == 400
    assert s["llm_calls"] == 15 and s["context_errors"] == 0 and len(s["per_question"]) == 5 and s["overall_output_tok_s"] > 0
