"""Aggregate per-question scores into per-repeat metrics, then mean and spread across repeats."""

from __future__ import annotations

import statistics
from collections import defaultdict
from collections.abc import Callable
from typing import Any

Record = dict[str, Any]


def _mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def _rate(recs: list[Record], pred: Callable[[Record], bool]) -> float | None:
    return _mean([1.0 if pred(r) else 0.0 for r in recs])


def _vals(recs: list[Record], key: str) -> list[float]:
    return [float(r[key]) for r in recs if r.get(key) is not None]


def _verifier_metrics(recs: list[Record]) -> dict[str, float | None]:
    """single_verifier metrics. Verdict-based fixed/broke use tiers 2-4 (a tier-1 verdict is almost always
    not_applicable); tier 1 is reported on exact match. Verifier errors are excluded from the intervention
    denominator and reported as their own rate."""
    got = [r for r in recs if r.get("verifier_decision") is not None]
    attempted = [r for r in got if r["verifier_decision"] != "skipped"]
    verified = [r for r in got if r["verifier_decision"] in ("accept", "reject")]
    rejects = [r for r in verified if r["verifier_decision"] == "reject"]
    j_verified = [r for r in verified if r["tier"] >= 2]
    j_rejects = [r for r in rejects if r["tier"] >= 2]
    t1_rejects = [r for r in rejects if r["tier"] == 1]

    def fixed(r: Record) -> bool:
        return not r["initial_verdict_correct"] and r["verdict_correct"]

    def broke(r: Record) -> bool:
        return bool(r["initial_verdict_correct"]) and not r["verdict_correct"]

    j_all = [r for r in recs if r["tier"] >= 2 and r.get("initial_verdict_correct") is not None]
    t1_all = [r for r in recs if r["tier"] == 1 and r.get("initial_em") is not None]
    out: dict[str, float | None] = {
        "verifier_error_rate": _rate(attempted, lambda r: r["verifier_decision"] == "error"),
        "intervention_rate": _rate(verified, lambda r: r["verifier_decision"] == "reject"),
        "verdict_changed_rate": _rate(verified, lambda r: bool(r["verdict_changed"])),
        "revision_failed_rate": _rate(rejects, lambda r: bool(r["revision_failed"])),
        "interventions_t2_4": float(len(j_rejects)) if got else None,
        "intervention_fixed_rate": _rate(j_rejects, fixed),
        "intervention_broke_rate": _rate(j_rejects, broke),
        "net_fixes_per_verified_t2_4": ((sum(map(fixed, j_rejects)) - sum(map(broke, j_rejects))) / len(j_verified))
        if j_verified else None,
        "tier1_em_fixed_rate": _rate(t1_rejects, lambda r: not r["initial_em"] and bool(r["em"])),
        "tier1_em_broke_rate": _rate(t1_rejects, lambda r: bool(r["initial_em"]) and not r["em"]),
        "initial_verdict_accuracy": _rate(j_all, lambda r: bool(r["initial_verdict_correct"])),
        "initial_tier1_exact_match": _rate(t1_all, lambda r: bool(r["initial_em"])),
    }
    for key in ("strict_precision", "strict_recall", "lenient_precision", "lenient_recall"):
        out[f"initial_{key}"] = _mean(_vals(got, f"initial_{key}"))
    for name in ("agent", "verifier", "revision"):
        out[f"{name}_input_tokens_per_q"] = _mean(_vals(recs, f"{name}_input_tokens"))
        out[f"{name}_output_tokens_per_q"] = _mean(_vals(recs, f"{name}_output_tokens"))
    return out


def _orchestrator_metrics(recs: list[Record]) -> dict[str, float | None]:
    got = [r for r in recs if r.get("n_parts") is not None]
    n_spec = sum(r["n_parts"] for r in got)
    out: dict[str, float | None] = {
        "parts_selected_per_q": _mean(_vals(got, "n_parts")),
        "multi_part_rate": _rate(got, lambda r: r["n_parts"] >= 2),
        "routing_recall": _mean(_vals(got, "routing_recall")),  # questions with gold rules only
        "routing_all_gold_parts_rate": _rate([r for r in got if r.get("routing_all_gold_parts") is not None],
                                             lambda r: bool(r["routing_all_gold_parts"])),
        "routing_failed_rate": _rate(got, lambda r: bool(r["routing_failed"])),
        "routing_truncated_rate": _rate(got, lambda r: bool(r["routing_truncated"])),
        "specialist_failure_rate": (sum(r["n_specialists_failed"] for r in got) / n_spec) if n_spec else None,
        # Routing precision: of the specialists that answered, the share that found no relevant rules in their part.
        "specialist_no_relevant_rate": (sum(r.get("n_specialists_no_relevant") or 0 for r in got) / n_answered)
        if (n_answered := sum(r["n_parts"] - r["n_specialists_failed"] for r in got)) else None,
        "no_relevant_for_all_rate": _rate([r for r in got if r["n_parts"] - r["n_specialists_failed"] > 0],
                                          lambda r: (r.get("n_specialists_no_relevant") or 0) == r["n_parts"] - r["n_specialists_failed"]),
        # Of the rules each specialist cited, the share in its own part (specialists that cite something; pooled over
        # specialists, not questions). Low = specialists lean on other parts' rules: needless or wrong routing.
        "specialist_own_part_share": _mean([x for r in got for x in (r.get("own_part_shares") or [])]),
        # overlap and speed-up are defined for questions with two or more specialists
        "retrieval_overlap_share": _mean(_vals(got, "retrieval_overlap_share")),
        "redundant_retrieval_share": _mean(_vals(got, "redundant_retrieval_share")),
        "specialists_wall_s": _mean(_vals(got, "specialists_wall_s")),
        "specialists_sum_s": _mean(_vals(got, "specialists_sum_s")),
        "specialist_parallel_speedup": _mean([r["specialists_sum_s"] / r["specialists_wall_s"] for r in got
                                              if r.get("n_parts", 0) >= 2 and r.get("specialists_wall_s")]),
    }
    for name in ("router", "specialist", "merger"):
        out[f"{name}_input_tokens_per_q"] = _mean(_vals(got, f"{name}_input_tokens"))
        out[f"{name}_output_tokens_per_q"] = _mean(_vals(got, f"{name}_output_tokens"))
    return out


def _consistency_metrics(recs: list[Record]) -> dict[str, float | None]:
    got = [r for r in recs if r.get("sc_samples") is not None]
    n_samples = sum(r["sc_samples"] for r in got)
    return {
        # Agreement among the k samples: of the samples that voted, the share on the winning answer. 1.0 = unanimous.
        "sc_agreement": _mean(_vals(got, "sc_agreement")),
        "sc_verdict_agreement": _mean(_vals(got, "sc_verdict_agreement")),
        "sc_unanimous_rate": _rate(got, lambda r: bool(r["sc_unanimous"])),
        "sc_tie_rate": _rate(got, lambda r: bool(r["sc_tie"])),  # votes decided by the earliest-sample tie rule
        "sc_failed_sample_rate": (sum(r["sc_failed_samples"] for r in got) / n_samples) if n_samples else None,
    }


VERDICT_CLASSES = ("allowed", "not_allowed", "not_specified")


def _verdict_recalls(judged: list[Record]) -> dict[str, float | None]:
    out: dict[str, float | None] = {
        f"recall_{c}": _rate([r for r in judged if r.get("verdict_gold") == c], lambda r: bool(r["verdict_correct"]))
        for c in VERDICT_CLASSES
    }
    present = [v for v in out.values() if v is not None]
    out["balanced_accuracy"] = sum(present) / len(present) if present else None
    return out


def metrics_for(recs: list[Record]) -> dict[str, float | None]:
    judged = [r for r in recs if r["tier"] >= 2]
    tier1 = [r for r in recs if r["tier"] == 1]
    cited_total = sum(len(r["cited"]) for r in recs)
    lat = sorted(r["latency_s"] for r in recs)
    m: dict[str, float | None] = {
        "n": float(len(recs)),
        "verdict_accuracy": _rate(judged, lambda r: r["verdict_correct"]),  # tiers 2-4, failures count as wrong
        "verdict_accuracy_excl_failed": _rate([r for r in judged if not r["failed"]], lambda r: r["verdict_correct"]),
        "tier1_not_applicable_rate": _rate(tier1, lambda r: r["verdict_correct"]),
        # Per-verdict recall over tiers 2-4 (failures count as wrong) and their mean, the balanced accuracy: it does not let
        # the large classes hide a failure on a small one (not_specified is only ~10 of ~110 questions). A class with no
        # question is undefined and left out of the mean. not_specified questions are the Event-Handbook deferrals: its
        # recall is how often a setup says the rules do not give the answer. Over-abstention: how often it says so when
        # the rules do decide the question.
        **_verdict_recalls(judged),
        "abstention_rate_on_definite": _rate([r for r in judged if r.get("verdict_gold") in ("allowed", "not_allowed")],
                                             lambda r: r.get("verdict_pred") == "not_specified"),
        "tier1_exact_match": _rate(tier1, lambda r: bool(r["em"])),
        "tier1_contains": _rate(tier1, lambda r: bool(r["contains"])),
        "format_error_rate": _rate(recs, lambda r: r["format_error"]),
        "api_error_rate": _rate(recs, lambda r: r["api_error"]),
        "step_limit_forced_rate": _rate(recs, lambda r: r["step_limit_forced"]),
        # Share of questions with at least one invalid submission (the agent was told and could resubmit once); records
        # from before this field existed are left out rather than counted as zero.
        "invalid_submit_rate": _rate([r for r in recs if "invalid_submits" in r], lambda r: r["invalid_submits"] > 0),
        "invalid_submits_per_q": _mean(_vals(recs, "invalid_submits")),
        "citation_rate": _rate(recs, lambda r: r["has_citation"]),
        "strict_precision": _mean(_vals(recs, "strict_precision")),  # over answers that cite something
        # Recall is undefined (None) for a question without gold rules: excluded, not scored 0. A question that
        # has gold rules but cites nothing has recall 0.0 and is included.
        "strict_recall": _mean(_vals(recs, "strict_recall")),
        "lenient_precision": _mean(_vals(recs, "lenient_precision")),
        "lenient_recall": _mean(_vals(recs, "lenient_recall")),
        "hallucinated_id_rate": (sum(r["n_hallucinated_ids"] for r in recs) / cited_total) if cited_total else None,
        "trajectory_recall": _mean(_vals(recs, "trajectory_recall")),  # retrieval setups only
        "input_tokens_per_q": _mean(_vals(recs, "input_tokens")),
        "output_tokens_per_q": _mean(_vals(recs, "output_tokens")),  # includes thinking
        "llm_calls_per_q": _mean(_vals(recs, "llm_calls")),
        "tool_rounds_per_q": _mean(_vals(recs, "tool_rounds")),
        "latency_mean_s": _mean(lat),
        "latency_p50_s": statistics.median(lat) if lat else None,
        "cost_usd_per_q": _mean(_vals(recs, "cost_usd")),
    }
    m.update(_verifier_metrics(recs))
    m.update(_orchestrator_metrics(recs))
    m.update(_consistency_metrics(recs))
    for k in ("5", "10", "20"):
        m[f"static_recall@{k}"] = _mean([r["static_recall"][k] for r in recs if k in r["static_recall"]])
    return m


def _across(per_repeat: list[dict[str, float | None]]) -> dict[str, dict[str, float | int | None]]:
    out: dict[str, dict[str, float | int | None]] = {}
    for key in per_repeat[0]:
        xs = [v for m in per_repeat if (v := m[key]) is not None]
        out[key] = {
            "mean": statistics.fmean(xs) if xs else None,
            "std": statistics.stdev(xs) if len(xs) > 1 else None,
            "min": min(xs) if xs else None,
            "max": max(xs) if xs else None,
            "n_repeats": len(xs),
        }
    return out


def summarise(records: list[Record], pricing_verified: bool) -> dict[str, Any]:
    by_repeat: dict[int, list[Record]] = defaultdict(list)
    for r in records:
        by_repeat[r["repeat"]].append(r)
    repeats = sorted(by_repeat)

    def group(pred: Callable[[Record], bool]) -> dict[str, Any]:
        per = [metrics_for([r for r in by_repeat[i] if pred(r)]) for i in repeats]
        return _across(per) if per and per[0]["n"] else {}

    totals = {
        "input_tokens": sum(r["input_tokens"] for r in records),
        "output_tokens": sum(r["output_tokens"] for r in records),
        "cost_usd": sum(r["cost_usd"] for r in records),
    }
    return {
        "n_records": len(records),
        "n_repeats": len(repeats),
        "pricing_verified": pricing_verified,
        "totals": totals,
        "overall": group(lambda r: True),
        "by_tier": {str(t): group(lambda r, t=t: r["tier"] == t) for t in (1, 2, 3, 4)},  # type: ignore[misc]
    }


PRIMARY_ROWS = [
    "verdict_accuracy", "balanced_accuracy", "verdict_accuracy_excl_failed", "recall_allowed", "recall_not_allowed",
    "recall_not_specified", "abstention_rate_on_definite",
    "format_error_rate", "api_error_rate",
    "step_limit_forced_rate", "invalid_submit_rate", "invalid_submits_per_q", "citation_rate", "strict_precision", "strict_recall", "lenient_precision",
    "lenient_recall", "hallucinated_id_rate", "static_recall@5", "static_recall@10", "static_recall@20",
    "trajectory_recall", "tier1_exact_match", "tier1_contains", "tier1_not_applicable_rate",
    "input_tokens_per_q", "output_tokens_per_q", "llm_calls_per_q", "tool_rounds_per_q", "latency_mean_s",
    "cost_usd_per_q",
]


VERIFIER_ROWS = [
    "verifier_error_rate", "intervention_rate", "verdict_changed_rate", "revision_failed_rate", "interventions_t2_4",
    "intervention_fixed_rate", "intervention_broke_rate", "net_fixes_per_verified_t2_4", "tier1_em_fixed_rate",
    "tier1_em_broke_rate", "initial_verdict_accuracy", "initial_tier1_exact_match", "initial_strict_precision",
    "initial_strict_recall", "initial_lenient_precision", "initial_lenient_recall",
    "agent_input_tokens_per_q", "agent_output_tokens_per_q", "verifier_input_tokens_per_q",
    "verifier_output_tokens_per_q", "revision_input_tokens_per_q", "revision_output_tokens_per_q",
]


ORCHESTRATOR_ROWS = [
    "parts_selected_per_q", "multi_part_rate", "routing_recall", "routing_all_gold_parts_rate", "routing_failed_rate",
    "routing_truncated_rate", "specialist_failure_rate", "specialist_no_relevant_rate", "no_relevant_for_all_rate",
    "specialist_own_part_share",
    "retrieval_overlap_share", "redundant_retrieval_share",
    "specialists_wall_s", "specialists_sum_s", "specialist_parallel_speedup", "router_input_tokens_per_q", "router_output_tokens_per_q",
    "specialist_input_tokens_per_q", "specialist_output_tokens_per_q", "merger_input_tokens_per_q",
    "merger_output_tokens_per_q",
]


CONSISTENCY_ROWS = ["sc_agreement", "sc_verdict_agreement", "sc_unanimous_rate", "sc_tie_rate", "sc_failed_sample_rate"]


def _fmt(cell: dict[str, Any] | None, key: str) -> str:
    if not cell or cell.get("mean") is None:
        return "n/a"
    mean, std = cell["mean"], cell["std"]
    if key.endswith(("_tokens_per_q", "_s")) or key in {"llm_calls_per_q", "tool_rounds_per_q", "interventions_t2_4", "invalid_submits_per_q",
                                                                  "parts_selected_per_q"}:
        base = f"{mean:,.1f}" if mean < 100 else f"{mean:,.0f}"
        return base + (f" ± {std:.1f}" if std is not None else "")
    if key == "cost_usd_per_q":
        return f"${mean:.4f}" + (f" ± {std:.4f}" if std is not None else "")
    return f"{mean:.3f}" + (f" ± {std:.3f}" if std is not None else "")


def render_table(summaries: dict[str, dict[str, Any]], group: str = "overall") -> str:
    names = list(summaries)
    has_verifier = any(
        (s["overall"] if group == "overall" else s["by_tier"].get(group, {})).get("intervention_rate", {}).get("mean")
        is not None or (s["overall"].get("verifier_error_rate") or {}).get("mean") is not None
        for s in summaries.values()
    )
    has_orchestrator = any(
        (s["overall"] if group == "overall" else s["by_tier"].get(group, {})).get("parts_selected_per_q", {}).get("mean")
        is not None for s in summaries.values()
    )
    has_consistency = any(
        (s["overall"] if group == "overall" else s["by_tier"].get(group, {})).get("sc_agreement", {}).get("mean")
        is not None for s in summaries.values()
    )
    rows = (PRIMARY_ROWS + (VERIFIER_ROWS if has_verifier else []) + (ORCHESTRATOR_ROWS if has_orchestrator else [])
            + (CONSISTENCY_ROWS if has_consistency else []))

    def cell(name: str, key: str) -> str:
        s = summaries[name]
        g = s["overall"] if group == "overall" else s["by_tier"].get(group, {})
        c = g.get(key)
        text = _fmt(c, key)
        return text + (" (unverified prices)" if key == "cost_usd_per_q" and not s["pricing_verified"] and c else "")

    lines = ["| metric | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for key in rows:
        lines.append(f"| {key} | " + " | ".join(cell(n, key) for n in names) + " |")
    reps = ", ".join(f"{n}: {s['n_repeats']} repeats" for n, s in summaries.items())
    return "\n".join(lines) + f"\n\n(mean ± std over repeats; {reps}; tokens per question include thinking)"
