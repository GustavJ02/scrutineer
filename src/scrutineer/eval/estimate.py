"""What an experiment will cost, estimated before it runs (``scripts/run_experiment.py --dry-run``).

Tokens and LLM calls per question come from *measured* runs (``configs/estimates.yaml``, written by
``scripts/make_estimates.py`` from finished runs). They were measured on one model, so for any other model they are a
proxy: the API cost of Sonnet is the Haiku token profile at Sonnet's (unverified) prices, and a local model's output
tokens are scaled by an explicit, unmeasured ``est_output_multiplier`` from its config. The runtime of a local model
uses decode and prefill speeds from its config (unmeasured until someone measures them). None of this is a result;
it only has to be good enough to catch a wrong order of magnitude before money or GPU hours are spent.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ..config import CONFIGS
from ..llm.base import ModelConfig, Usage

ESTIMATES_PATH = CONFIGS / "estimates.yaml"
METHOD_SETUPS = ("closed_book", "single", "single_verifier", "single_orchestrator", "single_high_effort")


@dataclass
class Profile:
    input_tokens: float
    output_tokens: float
    llm_calls: float
    source: str  # the run it was measured in
    model: str = ""  # the model it was measured on


def load_profiles(path: Path = ESTIMATES_PATH, model: str | None = None) -> dict[str, Profile]:
    """Token profiles per setup. ``profiles`` in the file is keyed by model; for ``model`` its own measurements are used and any
    setup it lacks falls back to the default model's (a proxy, and the estimate says so)."""
    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text()) or {}
    by_model: dict[str, dict[str, Any]] = data.get("profiles", {})

    def build(name: str) -> dict[str, Profile]:
        return {k: Profile(v["input_tokens"], v["output_tokens"], v["llm_calls"], v.get("run", ""), name)
                for k, v in by_model.get(name, {}).items()}

    out = build(data.get("default_model", ""))
    if model:
        out.update(build(model))
    return out


def setup_key(setup: str | None, system_name: str, model_effort: str | None) -> str:
    if setup:
        return setup
    if system_name == "single" and model_effort == "high":
        return "single_high_effort"
    return system_name


def per_question(key: str, samples: int, profiles: dict[str, Profile]) -> Profile | None:
    """The measured profile of a setup; self-consistency is k independent runs of ``single``, so k times its profile."""
    if key == "single_self_consistency":
        base = profiles.get("single")
        return Profile(base.input_tokens * samples, base.output_tokens * samples, base.llm_calls * samples, base.source, base.model) if base else None
    return profiles.get(key)


def estimate(n_questions: int, repeats: int, key: str, samples: int, model: ModelConfig, concurrency: int,
             budget_usd: float | None, profiles: dict[str, Profile]) -> dict[str, Any] | None:
    prof = per_question(key, samples, profiles)
    if prof is None:
        return None
    runs = n_questions * repeats
    in_tok = runs * prof.input_tokens
    out_tok = runs * prof.output_tokens * model.est_output_multiplier
    calls = runs * prof.llm_calls
    est: dict[str, Any] = {"model": model.model_id, "setup_key": key, "runs": runs, "input_tokens": in_tok, "output_tokens": out_tok, "calls": calls,
                           "profile_run": prof.source, "profile_model": prof.model, "output_multiplier": model.est_output_multiplier,
                           "per_run": {"input": prof.input_tokens, "output": prof.output_tokens * model.est_output_multiplier,
                                       "calls": prof.llm_calls}}
    if model.provider == "anthropic":
        est["cost_usd"] = Usage(int(in_tok), int(out_tok)).cost_usd(model.pricing)
        est["pricing_verified"] = model.pricing_verified
        est["budget_usd"] = budget_usd
        est["over_budget"] = budget_usd is not None and est["cost_usd"] > budget_usd
    elif model.est_output_tok_s and model.est_prefill_tok_s:
        seconds = in_tok / model.est_prefill_tok_s + out_tok / model.est_output_tok_s
        est["single_stream_hours"] = seconds / 3600
        est["concurrency"] = max(1, concurrency)
        est["hours_at_concurrency_if_linear"] = seconds / 3600 / max(1, concurrency)  # an optimistic bound: batching is sub-linear
    else:
        est["runtime_note"] = "set est_output_tok_s and est_prefill_tok_s in the model config to get a runtime estimate"
    return est


def render(est: dict[str, Any] | None, key: str) -> str:
    if est is None:
        return f"  estimate: no measured profile for setup {key!r} in configs/estimates.yaml (python scripts/make_estimates.py)"
    def m(x: float) -> str:
        return f"{x / 1e6:.2f}M" if x >= 1e6 else f"{x / 1e3:.0f}k"

    p = est["per_run"]
    same = est["profile_model"] == est.get("model")
    lines = [f"  estimate (token profile measured on {est['profile_model'] or 'another model'} in {est['profile_run']}"
             + ("" if same else "; a proxy for this model") + "):",
             f"    {est['runs']} runs x ({p['input'] / 1e3:.1f}k in, {p['output'] / 1e3:.1f}k out, {p['calls']:.1f} LLM calls) = "
             f"{m(est['input_tokens'])} input tokens, {m(est['output_tokens'])} output tokens (incl. thinking), {est['calls']:,.0f} calls"]
    if est["output_multiplier"] != 1.0:
        lines.append(f"    output tokens include an UNMEASURED multiplier of {est['output_multiplier']} (est_output_multiplier in the model config)")
    if "cost_usd" in est:
        flag = "" if est["pricing_verified"] else " (UNVERIFIED prices)"
        lines.append(f"    cost: ${est['cost_usd']:.2f}{flag}" + (f", budget cap ${est['budget_usd']:.2f}" if est["budget_usd"] is not None else ", no budget cap"))
        if est["over_budget"]:
            lines.append(f"    WARNING: the estimate exceeds the budget cap; runs beyond ${est['budget_usd']:.2f} would be skipped. Raise budget_usd.")
    elif "single_stream_hours" in est:
        lines.append(f"    runtime (decode/prefill speeds from the model config, UNMEASURED): {est['single_stream_hours']:.1f} h one stream; "
                     f">= {est['hours_at_concurrency_if_linear']:.1f} h at concurrency {est['concurrency']} (optimistic: batching is sub-linear)")
    else:
        lines.append(f"    runtime: {est['runtime_note']}")
    return "\n".join(lines)
