from __future__ import annotations

from pathlib import Path

import pytest

from scrutineer.eval.compare import confusion, confusion_table, paired_bootstrap, paired_table, per_question
from scrutineer.eval.report import RunData


def rec(qid: str, correct: bool, gold: str = "allowed", pred: str | None = None, repeat: int = 1, split: str = "test",
        tokens: int = 100) -> dict[str, object]:
    return {"id": qid, "split": split, "verdict_gold": gold, "verdict_pred": pred or (gold if correct else "not_allowed"),
            "verdict_correct": correct, "repeat": repeat, "input_tokens": tokens, "output_tokens": 0}


def run(setup: str, records: list[dict[str, object]], model: str = "m") -> RunData:
    return RunData(Path("runs/x"), {}, records, model, setup, {})


def test_per_question_averages_repeats_and_keeps_only_test_questions_with_a_verdict() -> None:
    recs = [rec("a", True, repeat=1), rec("a", False, repeat=2), rec("b", True), rec("t1", True, gold="not_applicable"),
            rec("dev", True, split="dev")]
    assert per_question(recs) == {"a": 0.5, "b": 1.0}  # tier 1 (no verdict) and the dev split are not in it
    assert per_question(recs, "dev") == {"dev": 1.0}


def test_identical_setups_have_a_zero_difference_with_a_zero_interval() -> None:
    a = {f"q{i}": 1.0 if i % 3 else 0.0 for i in range(30)}
    assert paired_bootstrap(a, dict(a)) == (0.0, 0.0, 0.0, 0)


def test_the_interval_excludes_zero_for_a_consistent_gain_and_includes_it_for_a_single_flip() -> None:
    base = {f"q{i}": 0.0 for i in range(40)}
    better = {f"q{i}": 1.0 if i < 20 else 0.0 for i in range(40)}  # 20 of 40 questions fixed
    m, lo, hi, k = paired_bootstrap(better, base)
    assert m == pytest.approx(0.5) and lo > 0.3 and hi < 0.7 and k == 20
    one = {**base, "q0": 1.0}  # one question out of 40: noise
    m, lo, hi, k = paired_bootstrap(one, base)
    assert m == pytest.approx(1 / 40) and lo == 0.0 and hi > 0.0 and k == 1
    assert paired_bootstrap({"a": 1.0}, {"b": 0.0}) == (0.0, 0.0, 0.0, 0)  # no question in common


def test_paired_table_compares_each_setup_with_the_base_of_the_same_model_and_gives_the_token_ratio() -> None:
    qs = [f"q{i}" for i in range(20)]
    single = run("single", [rec(q, i < 10, tokens=100) for i, q in enumerate(qs)])
    verifier = run("single_verifier", [rec(q, i < 10, tokens=250) for i, q in enumerate(qs)])
    other = run("closed_book", [rec(q, False, tokens=20) for q in qs], model="n")  # a model without a baseline cell
    text = paired_table([single, verifier, other])
    lines = text.splitlines()
    assert "(baseline)" in lines[2] and "0.500 (n=20)" in lines[2]
    assert "+0.000 [+0.000, +0.000]" in lines[3] and "| 0 | 2.5x |" in lines[3]
    assert lines[4].endswith("| n/a | - | n/a |")


def test_confusion_counts_gold_against_predicted_and_reports_a_bias() -> None:
    recs = [rec("a", True, "allowed"), rec("b", False, "allowed"), rec("c", False, "allowed"), rec("d", True, "not_allowed"),
            rec("e", False, "not_specified", pred="allowed"), rec("t1", True, gold="not_applicable")]
    c = confusion(recs)
    assert c[("allowed", "allowed")] == 1 and c[("allowed", "not_allowed")] == 2 and c[("not_specified", "allowed")] == 1
    assert sum(c.values()) == 5  # the tier-1 record is not in it
    line = confusion_table([run("closed_book", recs)]).splitlines()[2]
    assert "0.60 / 0.20 / 0.20" in line  # gold share
    assert "0.40 / 0.60 / 0.00" in line  # it predicts not_allowed 3 of 5 times, the gold has it once: a bias towards forbidding
    assert "0.33 / 1.00 / 0.00" in line and line.endswith("| 0 of 5 runs |")  # recall per gold verdict; never wrongly not_specified
