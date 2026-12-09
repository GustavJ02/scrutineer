from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from scrutineer.eval.metrics import Score
from scrutineer.eval.report import (
    FAILURE_COLUMNS,
    build_report,
    failure_kind,
    failure_rows,
    fmt,
    infer_setup,
    load_run,
    main_table,
    pick_runs,
    tier_table,
)

BASE = Score(id="q", tier=2, repeat=1, split="test", failed=False, format_error=False, api_error=False, stop="submitted", step_limit_forced=False,
             verdict_pred="allowed", verdict_gold="allowed", verdict_correct=True, cited=["A 1.1.1"], has_citation=True,
             n_hallucinated_ids=0, strict_precision=1.0, strict_recall=1.0, lenient_precision=1.0, lenient_recall=1.0,
             input_tokens=1000, output_tokens=100, latency_s=2.0, static_recall={"5": 1.0, "10": 1.0, "20": 1.0})


def rec(**kw: Any) -> dict[str, Any]:
    return replace(BASE, **kw).to_dict()


def make_run(root: Path, stamp: str, model: str, setup: str | None, records: list[dict[str, Any]], system: str = "single",
             effort: str | None = None, traces: list[dict[str, Any]] | None = None) -> Path:
    d = root / f"{stamp}_{model}_{setup or system}"
    d.mkdir(parents=True)
    cfg = {"experiment": {"name": f"e_{setup or system}", "setup": setup}, "model": {"name": model, "effort": effort, "pricing_verified": False},
           "system": {"name": system}, "benchmark": {}, "config_hash": "abc"}
    (d / "config.resolved.json").write_text(json.dumps(cfg))
    (d / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (d / "traces.jsonl").write_text("".join(json.dumps(t) + "\n" for t in (traces or [])))
    return d


def two_repeats(correct_r1: bool, correct_r2: bool, tier: int = 2) -> list[dict[str, Any]]:
    return [rec(id="a", tier=tier, repeat=1, verdict_correct=correct_r1), rec(id="a", tier=tier, repeat=2, verdict_correct=correct_r2)]


def test_setup_is_explicit_or_inferred() -> None:
    assert infer_setup({"experiment": {"setup": "my_setup"}, "system": {"name": "single"}, "model": {}}) == "my_setup"
    assert infer_setup({"experiment": {}, "system": {"name": "single"}, "model": {"effort": "high"}}) == "single_high_effort"
    assert infer_setup({"experiment": {}, "system": {"name": "single"}, "model": {"effort": "medium"}}) == "single"
    assert infer_setup({"experiment": {}, "system": {"name": "single_verifier"}, "model": {"effort": "high"}}) == "single_verifier"


def test_one_run_per_cell_unless_latest_and_grid_order(tmp_path: Path) -> None:
    a = make_run(tmp_path, "20261201T000000Z", "m1", "single", [rec()])
    b = make_run(tmp_path, "20261202T000000Z", "m1", "single", [rec()])
    c = make_run(tmp_path, "20261201T000000Z", "m1", "closed_book", [rec()], system="closed_book")
    with pytest.raises(ValueError, match="--latest"):
        pick_runs([a, b, c])
    runs = pick_runs([a, b, c], latest=True)
    assert [(r.model, r.setup, r.path.name[:8]) for r in runs] == [("m1", "closed_book", "20261201"), ("m1", "single", "20261202")]
    empty = make_run(tmp_path, "20261203T000000Z", "m2", "single", [])
    assert all(r.model == "m1" for r in pick_runs([a, c, empty]))  # a run without records is skipped


def test_tables_mean_std_over_repeats_and_latex_escaping(tmp_path: Path) -> None:
    run = make_run(tmp_path, "20261201T000000Z", "m_1", "single_verifier", two_repeats(True, False))
    r = load_run(run)
    md = main_table([r])
    assert "| m_1 | single_verifier | 0.500 ± 0.707 |" in md  # accuracy 1.0 and 0.0 over two repeats
    assert "| 1,100 ± 0 |" in md and "| 0.0 ± 0.0% |" in md  # tokens per question = input + output; no format errors
    tex = main_table([r], latex=True)
    assert r"m\_1 & single\_verifier" in tex and r"0.500 $\pm$ 0.707" in tex and r"\toprule" in tex and r"\bottomrule" in tex
    assert "1{,}100" in tex
    tiers = tier_table([r], latex=True)
    assert r"T2 acc." in tiers and "0.500" in tiers and "n/a" in tiers  # tiers without questions are n/a


def test_number_formatting() -> None:
    assert fmt(None, None) == "n/a" and fmt(0.5, None) == "0.500" and fmt(0.123, 0.01, "pct") == "12.3 ± 1.0%"
    assert fmt(12345.6, 12.0, "int") == "12,346 ± 12" and fmt(1234.5, None, "int", latex=True) == "1{,}234"
    assert fmt(0.25, 0.05, "frac", latex=True) == r"0.250 $\pm$ 0.050"


def test_failure_kind_per_tier_and_failure_class() -> None:
    assert failure_kind(rec()) is None
    assert failure_kind(rec(verdict_correct=False)) == "wrong_verdict"
    assert failure_kind(rec(tier=1, em=True, verdict_correct=False)) is None  # tier 1 is judged on exact match, not the verdict
    assert failure_kind(rec(tier=1, em=False)) == "tier1_em_miss"
    assert failure_kind(rec(failed=True, format_error=True, verdict_correct=False)) == "format_error"
    assert failure_kind(rec(failed=True, api_error=True, verdict_correct=False)) == "api_error"


def test_failure_export_joins_traces_and_leaves_the_category_empty(tmp_path: Path) -> None:
    records = [rec(id="x1", tier=2, verdict_correct=False, verdict_pred="not_allowed", verdict_gold="allowed", parts_selected=["T", "EV"],
                   own_part_shares=[1.0, 0.5], verifier_decision="reject", verifier_reason="cited rule differs", verdict_initial="allowed",
                   verdict_changed=True, trajectory_recall=0.5, sc_agreement=0.67, sc_tie=False),
               rec(id="x2", tier=2)]  # x2 is correct: not exported
    traces = [{"id": "x1", "repeat": 1, "answer": {"verdict": "not_allowed", "answer": "because", "short_answer": ""},
               "orchestration": {"routing": {"parts": ["T", "EV"], "reason": "both"}, "specialists_no_relevant": ["EV"],
                                 "specialists": {"T": {"answer": {"verdict": "allowed"}}, "EV": {"answer": {"verdict": "not_allowed"}}}},
               "consistency": {"verdict_counts": {"not_allowed": 2, "allowed": 1}}}]
    run = load_run(make_run(tmp_path, "20261201T000000Z", "m", "single_orchestrator", records, system="single_orchestrator", traces=traces))
    rows = failure_rows(run)
    assert len(rows) == 1
    r = rows[0]
    assert r["question_id"] == "x1" and r["failure_kind"] == "wrong_verdict" and r["answer"] == "because"
    assert r["routing_parts"] == "T; EV" and r["routing_reason"] == "both" and r["specialists_no_relevant"] == "EV"
    assert json.loads(r["specialist_verdicts"]) == {"T": "allowed", "EV": "not_allowed"} and json.loads(r["own_part_shares"]) == [1.0, 0.5]
    assert r["verifier_decision"] == "reject" and r["verdict_changed"] is True and r["static_recall@10"] == 1.0
    assert json.loads(r["sc_verdict_counts"]) == {"not_allowed": 2, "allowed": 1}
    assert r["failure_category"] == "" and r["notes"] == "" and set(r) == set(FAILURE_COLUMNS)  # the column to annotate by hand


def test_build_report_writes_every_artifact(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    runs = pick_runs([make_run(tmp_path / "runs", "20261201T000000Z", "m", "single", two_repeats(True, True)),
                      make_run(tmp_path / "runs", "20261201T000001Z", "m", "single_high_effort", two_repeats(False, True)),
                      make_run(tmp_path / "runs", "20261201T000002Z", "m2", "single", two_repeats(True, False))])
    out = tmp_path / "report"
    written = build_report(runs, out)
    for name in ("main_table.md", "main_table.tex", "tier_table.md", "tier_table.tex", "failures.csv", "accuracy_vs_tokens.png",
                 "accuracy_vs_tokens.pdf"):
        assert (out / name).exists() and (out / name).stat().st_size > 0 and name in written
    rows = list(csv.DictReader((out / "failures.csv").open()))
    assert {r["model"] for r in rows} == {"m", "m2"} and all(r["failure_category"] == "" for r in rows)
    assert (out / "accuracy_vs_tokens.png").read_bytes()[:4] == b"\x89PNG"


def test_main_table_has_balanced_accuracy_and_the_per_verdict_recall_table(tmp_path: Path) -> None:
    from scrutineer.eval.report import verdict_recall_table

    records = ([rec(id=f"a{i}", verdict_gold="allowed", verdict_pred="allowed") for i in range(4)]
               + [rec(id="n1", verdict_gold="not_allowed", verdict_pred="not_allowed"),
                  rec(id="n2", verdict_gold="not_allowed", verdict_pred="allowed", verdict_correct=False),
                  rec(id="s1", verdict_gold="not_specified", verdict_pred="not_specified"),
                  rec(id="s2", verdict_gold="not_specified", verdict_pred="allowed", verdict_correct=False),
                  rec(id="d1", verdict_gold="allowed", verdict_pred="not_specified", verdict_correct=False)])
    run = load_run(make_run(tmp_path, "20261201T000000Z", "m", "single", records))
    md = main_table([run])
    header = md.splitlines()[0].split("|")
    assert header[3].strip() == "Verdict acc." and header[4].strip() == "Balanced acc."  # next to each other
    # accuracy 6/9 over the nine questions; recalls: allowed 4/5, not_allowed 1/2, not_specified 1/2 -> mean 0.6
    row = [c.strip() for c in md.splitlines()[2].split("|")]
    assert row[3].startswith("0.667") and row[4].startswith("0.600")
    vr = verdict_recall_table([run])
    assert "| m | single | 5 | 2 | 2 | 0.800 | 0.500 | 0.500 | 0.600 |" in vr  # n per class, three recalls, balanced
    assert vr.splitlines()[2].rstrip().endswith("| 14.3% |")  # 1 of the 7 definite-gold answers said not_specified
    tex = verdict_recall_table([run], latex=True)
    assert r"\begin{tabular}" in tex and r"Recall not\_specified" in tex and r"\label{tab:verdictrecall}" in tex
