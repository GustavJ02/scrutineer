from __future__ import annotations

import json
from pathlib import Path

from test_report import make_run, rec

from scrutineer.eval.benchmark import Question, load_questions, split_for_path
from scrutineer.eval.metrics import score_run
from scrutineer.eval.report import (
    build_report,
    dev_vs_test_table,
    failure_rows,
    load_run,
    main_table,
    only_split,
    pick_runs,
    unsplit_count,
)
from scrutineer.llm.base import Pricing


def qline(qid: str, **kw: object) -> str:
    d = {"id": qid, "tier": 2, "question": "Q?", "gold_verdict": "allowed", "gold_answer": "x", "gold_rule_ids": ["A 1.1.1"],
         "source": "claude_draft", **kw}
    return json.dumps(d) + "\n"


def test_split_comes_from_the_file_unless_the_question_says_otherwise(tmp_path: Path) -> None:
    seed, batch = tmp_path / "seed.jsonl", tmp_path / "batch7.jsonl"
    seed.write_text(qline("s1") + qline("s2", split="test"))  # an explicit value wins
    batch.write_text(qline("b1") + qline("b2", split="dev"))
    qs = {q.id: q for q in load_questions([seed, batch])}
    assert [qs[i].effective_split for i in ("s1", "s2", "b1", "b2")] == ["dev", "test", "test", "dev"]
    assert split_for_path(Path("benchmark/questions/seed.jsonl")) == "dev" and split_for_path(Path("x/batch1.jsonl")) == "test"
    # a question built by hand (no file) is test: only the seed file is dev
    assert Question(id="q", tier=2, question="?", gold_verdict="allowed", gold_answer="x", gold_rule_ids=["A 1.1.1"],
                    source="claude_draft").effective_split == "test"


def test_the_derived_split_is_never_written_back_by_tools_that_rewrite_question_files(tmp_path: Path) -> None:
    f = tmp_path / "seed.jsonl"
    f.write_text(qline("s1") + qline("s2", split="dev"))
    qs = load_questions([f])
    dumped = [json.loads(q.model_dump_json()) for q in qs]
    assert "split" not in dumped[0]  # derived: not persisted, no `"split": null` either
    assert dumped[1]["split"] == "dev"  # explicit: kept
    assert '"split"' in json.dumps(Question.model_json_schema()) and Question.model_json_schema()["properties"]["split"]["default"] is None


def test_the_committed_schema_has_the_split_field() -> None:
    schema = json.loads((Path(__file__).resolve().parents[1] / "benchmark" / "schema.json").read_text())
    assert "split" in schema["properties"] and {"dev", "test"} <= {v for b in schema["properties"]["split"]["anyOf"] for v in b.get("enum", [])}


def test_the_seed_file_is_dev_and_everything_else_in_the_repo_is_test() -> None:
    root = Path(__file__).resolve().parents[1] / "benchmark" / "questions"
    for f in sorted(root.glob("*.jsonl")):
        assert {q.effective_split for q in load_questions([f])} == ({"dev"} if f.name == "seed.jsonl" else {"test"}), f.name


def test_a_scored_run_carries_the_split() -> None:
    from fakes import FakeLLM, submit
    from scrutineer.agents.systems import RunResult
    from scrutineer.agents.loop import run_agent

    run = run_agent(FakeLLM([("", [submit()])]), "s", "q", None, 2)
    for split, file in (("dev", "seed.jsonl"), ("test", "batch1.jsonl")):
        q = Question(id="q", tier=2, question="?", gold_verdict="allowed", gold_answer="x", gold_rule_ids=["A 1.1.1"], source="claude_draft")
        q._file_split = split_for_path(Path(file))
        sc = score_run(q, RunResult(run, [], []), repeat=1, wall_s=1.0, pricing=Pricing(), known_rule_ids={"A 1.1.1"}, static_recall={5: 1.0})
        assert sc.split == split and sc.to_dict()["split"] == split


# -- report ------------------------------------------------------------------------------------------------------------
def mixed_run(tmp_path: Path, model: str = "m", setup: str = "single", dev_ok: bool = True, test_ok: bool = False) -> Path:
    records = [rec(id="d1", split="dev", verdict_correct=dev_ok, input_tokens=2000), rec(id="t1", split="test", verdict_correct=test_ok),
               rec(id="t2", split="test", verdict_correct=test_ok)]
    return make_run(tmp_path, "20261201T000000Z", model, setup, records)


def test_main_tables_use_the_test_split_only_and_dev_vs_test_shows_both(tmp_path: Path) -> None:
    run = load_run(mixed_run(tmp_path, dev_ok=True, test_ok=False))
    test = only_split([run], "test")
    assert len(test) == 1 and {r["split"] for r in test[0].records} == {"test"}
    md = main_table(test)
    assert "| m | single | 0.000 |" in md  # test accuracy only (the dev question was correct and must not lift it)
    dv = dev_vs_test_table([run])
    assert "| m | single | 1 | 2 | 1.000 | 0.000 |" in dv  # n dev, n test, accuracy dev, accuracy test
    assert "Acc. dev" in dv and "Tokens/q test" in dv
    tex = dev_vs_test_table([run], latex=True)
    assert r"\begin{tabular}" in tex and "1.000" in tex and "0.000" in tex and r"\label{tab:devtest}" in tex


def test_a_run_with_only_dev_records_has_no_main_table_rows_but_still_a_dev_row(tmp_path: Path) -> None:
    run = load_run(make_run(tmp_path, "20261201T000000Z", "m", "single", [rec(id="d1", split="dev")]))
    assert only_split([run], "test") == []
    assert "| m | single | 1 | 0 | 1.000 | n/a |" in dev_vs_test_table([run])


def test_records_without_a_split_get_it_from_the_benchmark_named_in_the_config(tmp_path: Path) -> None:
    seed, batch = tmp_path / "seed.jsonl", tmp_path / "batch1.jsonl"
    seed.write_text(qline("old-dev"))
    batch.write_text(qline("old-test"))
    d = make_run(tmp_path / "runs", "20261201T000000Z", "m", "single",
                 [{k: v for k, v in rec(id=i).items() if k != "split"} for i in ("old-dev", "old-test", "ghost")])
    cfg = json.loads((d / "config.resolved.json").read_text())
    cfg["benchmark"] = {str(seed): "sha", str(batch): "sha"}  # a run from before the field existed names its benchmark files
    (d / "config.resolved.json").write_text(json.dumps(cfg))
    run = load_run(d)
    assert {r["id"]: r["split"] for r in run.records} == {"old-dev": "dev", "old-test": "test", "ghost": None}
    assert unsplit_count([run]) == 1  # a question that is not in the benchmark has no split: reported, in neither table


def test_failure_export_and_build_report_carry_the_split_and_write_the_comparison(tmp_path: Path) -> None:
    run = pick_runs([mixed_run(tmp_path / "runs", dev_ok=False, test_ok=False)])[0]
    rows = failure_rows(run)
    assert {r["split"] for r in rows} == {"dev", "test"} and len(rows) == 3  # every wrong answer of both splits
    written = build_report(pick_runs([mixed_run(tmp_path / "r2")]), tmp_path / "report", figures=False)
    assert {"dev_vs_test.md", "dev_vs_test.tex", "main_table.md"} <= set(written)
    assert "Test split." in (tmp_path / "report" / "main_table.tex").read_text()
