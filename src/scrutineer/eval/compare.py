"""Paired comparison of setups and verdict confusion, from the saved results of finished runs.

Accuracy near a ceiling cannot separate setups by eye: with ~100 questions two setups that differ by two points are statistically
indistinguishable. ``paired_bootstrap`` resamples the *questions* (the unit that carries the noise, each question's three repeats
averaged first) and gives a 95% interval for the accuracy difference between a setup and the baseline setup of the same model.
``confusion`` shows what a model answers against the gold verdict, which separates "knows less" from "is biased towards one verdict".
Test split, tiers 2-4 (the questions with a verdict) by default; failed runs count as wrong, like everywhere else.
"""

from __future__ import annotations

import random
import statistics
from collections import Counter, defaultdict
from typing import Any

from .aggregate import VERDICT_CLASSES
from .report import RunData, tokens_per_question


def per_question(records: list[dict[str, Any]], split: str = "test") -> dict[str, float]:
    """{question id: share of repeats with a correct verdict}, for the questions of one split that have a verdict (tiers 2-4)."""
    seen: dict[str, list[bool]] = defaultdict(list)
    for r in records:
        if r.get("split") == split and r.get("verdict_gold") not in (None, "not_applicable"):
            seen[r["id"]].append(bool(r["verdict_correct"]))
    return {q: sum(v) / len(v) for q, v in seen.items()}


def paired_bootstrap(a: dict[str, float], b: dict[str, float], n: int = 10000, seed: int = 0) -> tuple[float, float, float, int]:
    """(mean accuracy a - b, 2.5% and 97.5% bootstrap quantiles over questions, number of questions whose accuracy differs)."""
    ids = sorted(set(a) & set(b))
    if not ids:
        return 0.0, 0.0, 0.0, 0
    d = [a[i] - b[i] for i in ids]
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n))
    return sum(d) / len(d), means[int(0.025 * n)], means[int(0.975 * n) - 1], sum(1 for x in d if abs(x) > 1e-9)


def confusion(records: list[dict[str, Any]], split: str = "test") -> Counter[tuple[str, str]]:
    """Counts of (gold verdict, predicted verdict) over the runs of tiers 2-4; a run without a verdict counts as 'none'."""
    out: Counter[tuple[str, str]] = Counter()
    for r in records:
        if r.get("split") == split and r.get("verdict_gold") not in (None, "not_applicable"):
            out[(r["verdict_gold"], r.get("verdict_pred") or "none")] += 1
    return out


def paired_table(runs: list[RunData], base: str = "single", split: str = "test", n: int = 10000) -> str:
    """Markdown: per model and setup the accuracy, the paired difference to ``base`` with its 95% interval and the token ratio."""
    by_model: dict[str, dict[str, RunData]] = defaultdict(dict)
    for r in runs:
        by_model[r.model][r.setup] = r
    lines = [f"| model | setup | accuracy | minus {base} [95% CI] | questions that differ | tokens vs {base} |", "|---|---|---|---|---|---|"]
    for model, cells in by_model.items():
        ref = cells.get(base)
        ref_q = per_question(ref.records, split) if ref else {}
        ref_tok = tokens_per_question(ref)[0] if ref else None
        for setup, run in cells.items():
            q = per_question(run.records, split)
            if not q:
                continue
            acc = statistics.fmean(q.values())
            tok = tokens_per_question(run)[0]
            ratio = f"{tok / ref_tok:.1f}x" if tok and ref_tok else "n/a"
            if ref and setup != base:
                m, lo, hi, k = paired_bootstrap(q, ref_q, n)
                diff, differ = f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]", str(k)
            else:
                diff, differ = ("(baseline)" if setup == base else "n/a"), "-"
            lines.append(f"| {model} | {setup} | {acc:.3f} (n={len(q)}) | {diff} | {differ} | {ratio} |")
    return "\n".join(lines)


def _shares(counts: dict[str, int], total: int, keys: tuple[str, ...] | list[str] | None = None) -> str:
    return " / ".join(f"{counts[k] / total:.2f}" for k in (keys or VERDICT_CLASSES))


def confusion_table(runs: list[RunData], split: str = "test") -> str:
    """Markdown: per cell the share of each predicted verdict against the share in the gold labels, and recall per gold verdict."""
    cols = [*VERDICT_CLASSES, "none"]
    lines = ["| model | setup | gold share (allowed / not_allowed / not_specified) | predicted share | recall per gold verdict | wrong not_specified |",
             "|---|---|---|---|---|---|"]
    for run in runs:
        c = confusion(run.records, split)
        total = sum(c.values())
        if not total:
            continue
        gold = {g: sum(v for (gg, _), v in c.items() if gg == g) for g in VERDICT_CLASSES}
        pred = {p: sum(v for (_, pp), v in c.items() if pp == p) for p in cols}
        rec = {g: (c[(g, g)] / gold[g] if gold[g] else None) for g in VERDICT_CLASSES}
        wrong_ns = sum(v for (g, p), v in c.items() if p == "not_specified" and g != "not_specified")
        lines.append(f"| {run.model} | {run.setup} | {_shares(gold, total)} | {_shares(pred, total, VERDICT_CLASSES)}"
                     f"{' (+%d none)' % pred['none'] if pred['none'] else ''} | "
                     + " / ".join("n/a" if rec[g] is None else f"{rec[g]:.2f}" for g in VERDICT_CLASSES) + f" | {wrong_ns} of {total} runs |")
    return "\n".join(lines)
