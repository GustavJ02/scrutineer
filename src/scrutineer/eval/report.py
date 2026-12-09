"""Tables, LaTeX and the failure export for the written report, built from finished runs under ``runs/``.

Everything here is recomputed from ``results.jsonl`` / ``traces.jsonl`` / ``config.resolved.json`` of each run, so
metric changes apply to old runs too. A *cell* of the grid is (model, setup): the model is the model config's name,
the setup is the experiment's ``setup`` label (or, for older configs, inferred: ``single`` with effort ``high`` is
``single_high_effort``). Two runs for one cell are an error unless the latest is asked for explicitly.
"""

from __future__ import annotations

import csv
import json
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import ROOT
from .aggregate import summarise

SETUP_ORDER = ["closed_book", "single", "single_verifier", "single_orchestrator", "single_high_effort", "single_self_consistency"]
COMPUTE_CONTROLS = {"single_high_effort", "single_self_consistency"}  # compute-matched baselines, not the setups under study


@dataclass
class RunData:
    path: Path
    config: dict[str, Any]
    records: list[dict[str, Any]]
    model: str
    setup: str
    summary: dict[str, Any] = field(default_factory=dict)

    @property
    def run_id(self) -> str:
        return self.path.name


def infer_setup(cfg: dict[str, Any]) -> str:
    explicit = cfg.get("experiment", {}).get("setup")
    if explicit:
        return str(explicit)
    system = cfg["system"]["name"]
    if system == "single" and cfg["model"].get("effort") == "high":
        return "single_high_effort"
    return str(system)


def load_run(path: Path) -> RunData:
    cfg = json.loads((path / "config.resolved.json").read_text())
    records = [json.loads(line) for line in (path / "results.jsonl").read_text().splitlines() if line.strip()]
    run = RunData(path, cfg, records, str(cfg["model"]["name"]), infer_setup(cfg))
    run.summary = summarise(records, bool(cfg["model"].get("pricing_verified")))
    return run


def pick_runs(paths: list[Path], latest: bool = False) -> list[RunData]:
    """Load the runs and order them model-major, setups in grid order. One run per (model, setup)."""
    cells: dict[tuple[str, str], list[RunData]] = defaultdict(list)
    for p in paths:
        r = load_run(p)
        if r.records:
            cells[(r.model, r.setup)].append(r)
    out: list[RunData] = []
    for key, runs in cells.items():
        if len(runs) > 1 and not latest:
            raise ValueError(f"{len(runs)} runs for {key[0]} / {key[1]}: {[r.run_id for r in runs]}; pass --latest to take the newest")
        out.append(sorted(runs, key=lambda r: r.run_id)[-1])  # run ids start with a UTC timestamp

    def order(r: RunData) -> tuple[int, str, int, str]:
        s = SETUP_ORDER.index(r.setup) if r.setup in SETUP_ORDER else len(SETUP_ORDER)
        return (0, r.model, s, r.setup)

    return sorted(out, key=order)


# -- numbers --------------------------------------------------------------------------------------------------------
def _cell(run: RunData, key: str, tier: str = "overall") -> tuple[float | None, float | None]:
    g = run.summary["overall"] if tier == "overall" else run.summary["by_tier"].get(tier, {})
    c = g.get(key)
    return (c["mean"], c["std"]) if c else (None, None)


def tokens_per_question(run: RunData) -> tuple[float | None, float | None]:
    """Mean and spread over repeats of (input + output) tokens per question; output includes thinking."""
    per: dict[int, list[float]] = defaultdict(list)
    for r in run.records:
        per[r["repeat"]].append(r["input_tokens"] + r["output_tokens"])
    means = [statistics.fmean(v) for v in per.values()]
    return (statistics.fmean(means) if means else None, statistics.stdev(means) if len(means) > 1 else None)


def fmt(mean: float | None, std: float | None, kind: str = "frac", latex: bool = False) -> str:
    """kind: frac (0.123), pct (12.3 %), int (1,234), sec (4.5)."""
    if mean is None:
        return "n/a"
    pm = r" $\pm$ " if latex else " ± "
    if kind == "pct":
        body, spread = f"{100 * mean:.1f}", None if std is None else f"{100 * std:.1f}"
        unit = r"\%" if latex else "%"
        return body + (f"{pm}{spread}" if spread else "") + unit
    if kind == "int":
        body, spread = f"{mean:,.0f}".replace(",", "{,}" if latex else ","), None if std is None else f"{std:,.0f}"
    elif kind == "sec":
        body, spread = f"{mean:.1f}", None if std is None else f"{std:.1f}"
    else:
        body, spread = f"{mean:.3f}", None if std is None else f"{std:.3f}"
    return body + (f"{pm}{spread}" if spread else "")


MAIN_COLUMNS: list[tuple[str, str, str]] = [  # (header, metric key | special, format)
    ("Verdict acc.", "verdict_accuracy", "frac"),
    ("Acc. excl. fmt. err.", "verdict_accuracy_excl_failed", "frac"),
    ("Tier-1 EM", "tier1_exact_match", "frac"),
    ("Strict P", "strict_precision", "frac"),
    ("Strict R", "strict_recall", "frac"),
    ("Lenient P", "lenient_precision", "frac"),
    ("Lenient R", "lenient_recall", "frac"),
    ("Format err.", "format_error_rate", "pct"),
    ("Invalid submit", "invalid_submit_rate", "pct"),
    ("Tokens / q", "tokens", "int"),
    ("Latency (s)", "latency_mean_s", "sec"),
]


def _value(run: RunData, key: str, tier: str = "overall") -> tuple[float | None, float | None]:
    return tokens_per_question(run) if key == "tokens" else _cell(run, key, tier)


def _esc(s: str) -> str:
    return s.replace("_", r"\_").replace("%", r"\%")


def _table(runs: list[RunData], headers: list[str], cells: list[list[str]], latex: bool, caption: str,
           label: str) -> str:
    if latex:
        cols = "ll" + "r" * len(headers)
        lines = [r"\begin{table}[t]", r"\centering", r"\small", rf"\begin{{tabular}}{{{cols}}}", r"\toprule",
                 "Model & Setup & " + " & ".join(_esc(h) for h in headers) + r" \\", r"\midrule"]
        prev = None
        for run, row in zip(runs, cells, strict=True):
            if prev is not None and run.model != prev:
                lines.append(r"\midrule")
            prev = run.model
            lines.append(f"{_esc(run.model)} & {_esc(run.setup)} & " + " & ".join(row) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}", rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\end{table}"]
        return "\n".join(lines) + "\n"
    lines = ["| model | setup | " + " | ".join(headers) + " |", "|---|---|" + "---|" * len(headers)]
    for run, row in zip(runs, cells, strict=True):
        lines.append(f"| {run.model} | {run.setup} | " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def main_table(runs: list[RunData], latex: bool = False) -> str:
    cells = [[fmt(*_value(r, key), kind, latex) for _, key, kind in MAIN_COLUMNS] for r in runs]
    cap = ("Verdict accuracy (tiers 2--4, format errors counted as wrong), the same excluding format errors, tier-1 exact match, "
           "rule-ID precision/recall (strict and lenient), format-error and invalid-submit rates, tokens per question "
           "(input + output, including thinking) and latency. Mean $\\pm$ standard deviation over repeats.")
    return _table(runs, [h for h, _, _ in MAIN_COLUMNS], cells, latex, cap, "tab:main")


def tier_table(runs: list[RunData], latex: bool = False) -> str:
    headers = ["T1 EM", "T2 acc.", "T3 acc.", "T4 acc."]
    cells = []
    for r in runs:
        cells.append([fmt(*_cell(r, "tier1_exact_match", "1"), "frac", latex)]
                     + [fmt(*_cell(r, "verdict_accuracy", t), "frac", latex) for t in ("2", "3", "4")])
    cap = "Per-tier results: tier-1 exact match and verdict accuracy for tiers 2--4 (format errors counted as wrong)."
    return _table(runs, headers, cells, latex, cap, "tab:tiers")


# -- failure export -------------------------------------------------------------------------------------------------
FAILURE_COLUMNS = [
    "model", "setup", "run_id", "repeat", "question_id", "tier", "failure_kind", "question", "scenario", "gold_verdict",
    "gold_answer", "gold_rule_ids", "predicted_verdict", "short_answer", "answer", "cited_rule_ids", "stop", "format_error",
    "api_error", "step_limit_forced", "static_recall@10", "trajectory_recall", "n_hallucinated_ids",
    "verifier_decision", "verifier_reason", "verdict_initial", "verdict_changed",
    "routing_parts", "routing_reason", "specialist_verdicts", "specialists_no_relevant", "own_part_shares",
    "sc_verdict_counts", "sc_agreement", "sc_tie", "failure_category", "notes",
]


def failure_kind(rec: dict[str, Any]) -> str | None:
    """Why this record is wrong, or None when it is right. Tiers 2-4: the verdict; tier 1: exact match."""
    if rec.get("api_error"):
        return "api_error"
    if rec.get("format_error") or rec.get("failed"):
        return "format_error"
    if rec["tier"] == 1:
        return None if rec.get("em") else "tier1_em_miss"
    return None if rec["verdict_correct"] else "wrong_verdict"


def _questions(run: RunData) -> dict[str, Any]:
    from .benchmark import load_questions

    try:
        return {q.id: q for q in load_questions([ROOT / p for p in run.config.get("benchmark", {})])}
    except (OSError, ValueError):  # the benchmark is not on this machine: the gold columns stay empty
        return {}


def failure_rows(run: RunData) -> list[dict[str, Any]]:
    questions = _questions(run)
    traces: dict[tuple[str, int], dict[str, Any]] = {}
    tp = run.path / "traces.jsonl"
    if tp.exists():
        for line in tp.read_text().splitlines():
            if line.strip():
                t = json.loads(line)
                traces[(t["id"], t["repeat"])] = t
    rows = []
    for rec in run.records:
        kind = failure_kind(rec)
        if kind is None:
            continue
        q = questions.get(rec["id"])
        t = traces.get((rec["id"], rec["repeat"]), {})
        ans = t.get("answer") or {}
        orch, cons = t.get("orchestration") or {}, t.get("consistency") or {}
        spec = {p: (v["answer"] or {}).get("verdict") for p, v in (orch.get("specialists") or {}).items()}
        rows.append({
            "model": run.model, "setup": run.setup, "run_id": run.run_id, "repeat": rec["repeat"], "question_id": rec["id"],
            "tier": rec["tier"], "failure_kind": kind, "question": q.question if q else "", "scenario": (q.scenario or "") if q else "",
            "gold_verdict": rec["verdict_gold"], "gold_answer": q.gold_answer if q else "",
            "gold_rule_ids": "; ".join(q.gold_rule_ids) if q else "", "predicted_verdict": rec.get("verdict_pred") or "",
            "short_answer": ans.get("short_answer", ""), "answer": ans.get("answer", ""),
            "cited_rule_ids": "; ".join(rec.get("cited") or []), "stop": rec.get("stop", ""), "format_error": rec.get("format_error"),
            "api_error": rec.get("api_error"), "step_limit_forced": rec.get("step_limit_forced"),
            "static_recall@10": (rec.get("static_recall") or {}).get("10", ""), "trajectory_recall": _blank(rec.get("trajectory_recall")),
            "n_hallucinated_ids": rec.get("n_hallucinated_ids"),
            "verifier_decision": _blank(rec.get("verifier_decision")), "verifier_reason": _blank(rec.get("verifier_reason")),
            "verdict_initial": _blank(rec.get("verdict_initial")), "verdict_changed": _blank(rec.get("verdict_changed")),
            "routing_parts": "; ".join(rec.get("parts_selected") or []),
            "routing_reason": ((orch.get("routing") or {}).get("reason") or ""),
            "specialist_verdicts": json.dumps(spec) if spec else "",
            "specialists_no_relevant": "; ".join(orch.get("specialists_no_relevant") or []),
            "own_part_shares": json.dumps(rec["own_part_shares"]) if rec.get("own_part_shares") else "",
            "sc_verdict_counts": json.dumps(cons.get("verdict_counts")) if cons else "",
            "sc_agreement": _blank(rec.get("sc_agreement")), "sc_tie": _blank(rec.get("sc_tie")),
            "failure_category": "", "notes": "",  # to be annotated by hand (e.g. with the MAST failure taxonomy)
        })
    return rows


def _blank(v: Any) -> Any:
    return "" if v is None else v


def write_failures(runs: list[RunData], path: Path) -> int:
    rows = [r for run in runs for r in failure_rows(run)]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FAILURE_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def build_report(runs: list[RunData], out: Path, figures: bool = True) -> dict[str, Path]:
    """Write the tables (markdown and LaTeX), the failure CSV and the figure into ``out``."""
    out.mkdir(parents=True, exist_ok=True)
    files = {
        "main_table.md": main_table(runs), "main_table.tex": main_table(runs, latex=True),
        "tier_table.md": tier_table(runs), "tier_table.tex": tier_table(runs, latex=True),
    }
    written = {}
    for name, text in files.items():
        (out / name).write_text(text)
        written[name] = out / name
    write_failures(runs, out / "failures.csv")
    written["failures.csv"] = out / "failures.csv"
    if figures:
        from .figures import accuracy_vs_tokens

        for p in accuracy_vs_tokens(runs, out / "accuracy_vs_tokens"):
            written[p.name] = p
    return written
