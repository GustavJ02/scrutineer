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
        "tier1_exact_match": _rate(tier1, lambda r: bool(r["em"])),
        "tier1_contains": _rate(tier1, lambda r: bool(r["contains"])),
        "format_error_rate": _rate(recs, lambda r: r["format_error"]),
        "api_error_rate": _rate(recs, lambda r: r["api_error"]),
        "step_limit_forced_rate": _rate(recs, lambda r: r["step_limit_forced"]),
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
    for k in ("5", "10", "20"):
        m[f"static_recall@{k}"] = _mean([r["static_recall"][k] for r in recs if k in r["static_recall"]])
    return m


def _across(per_repeat: list[dict[str, float | None]]) -> dict[str, dict[str, float | int | None]]:
    out: dict[str, dict[str, float | int | None]] = {}
    for key in per_repeat[0]:
        xs = [m[key] for m in per_repeat if m[key] is not None]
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
    "verdict_accuracy", "verdict_accuracy_excl_failed", "format_error_rate", "api_error_rate",
    "step_limit_forced_rate", "citation_rate", "strict_precision", "strict_recall", "lenient_precision",
    "lenient_recall", "hallucinated_id_rate", "static_recall@5", "static_recall@10", "static_recall@20",
    "trajectory_recall", "tier1_exact_match", "tier1_contains", "tier1_not_applicable_rate",
    "input_tokens_per_q", "output_tokens_per_q", "llm_calls_per_q", "tool_rounds_per_q", "latency_mean_s",
    "cost_usd_per_q",
]


def _fmt(cell: dict[str, Any] | None, key: str) -> str:
    if not cell or cell.get("mean") is None:
        return "n/a"
    mean, std = cell["mean"], cell["std"]
    if key.endswith(("_tokens_per_q", "_s")) or key in {"llm_calls_per_q", "tool_rounds_per_q"}:
        base = f"{mean:,.1f}" if mean < 100 else f"{mean:,.0f}"
        return base + (f" ± {std:.1f}" if std is not None else "")
    if key == "cost_usd_per_q":
        return f"${mean:.4f}" + (f" ± {std:.4f}" if std is not None else "")
    return f"{mean:.3f}" + (f" ± {std:.3f}" if std is not None else "")


def render_table(summaries: dict[str, dict[str, Any]], group: str = "overall") -> str:
    names = list(summaries)

    def cell(name: str, key: str) -> str:
        s = summaries[name]
        g = s["overall"] if group == "overall" else s["by_tier"].get(group, {})
        c = g.get(key)
        text = _fmt(c, key)
        return text + (" (unverified prices)" if key == "cost_usd_per_q" and not s["pricing_verified"] and c else "")

    lines = ["| metric | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for key in PRIMARY_ROWS:
        lines.append(f"| {key} | " + " | ".join(cell(n, key) for n in names) + " |")
    reps = ", ".join(f"{n}: {s['n_repeats']} repeats" for n, s in summaries.items())
    return "\n".join(lines) + f"\n\n(mean ± std over repeats; {reps}; tokens per question include thinking)"
