from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from fakes import FakeLLM, review, routing, submit

from scrutineer.eval.benchmark import Question
from scrutineer.eval.report import load_run, main_table, only_split, pick_runs
from scrutineer.eval.rescore import rescore_run
from scrutineer.eval.runner import run_experiment
from scrutineer.retrieval.index import RuleIndex


def question(qid: str, tier: int = 2, verdict: str | None = "allowed", **kw: Any) -> Question:
    base: dict[str, Any] = dict(id=qid, tier=tier, question=f"Is {qid} allowed?", scenario="A scenario.",
                                gold_verdict=verdict if tier > 1 else None, gold_answer="25 mm" if tier == 1 else "x",
                                gold_rule_ids=["A 1.1.1"], source="claude_draft")
    return Question(**{**base, **kw})


def write_questions(path: Path, qs: list[Question]) -> Path:
    path.write_text("".join(q.model_dump_json() + "\n" for q in qs))
    return path


def sub(verdict: str = "allowed", ids: list[str] | None = None, short: str = "", cid: str = "s") -> tuple[str, list[Any]]:
    from scrutineer.llm.base import ToolCall

    return "", [ToolCall(cid, "submit_answer", {"verdict": verdict, "answer": "ok", "short_answer": short, "cited_rule_ids": ids or ["A 1.1.1"]})]


def get_rule(cid: str = "g") -> tuple[str, list[Any]]:
    from scrutineer.llm.base import ToolCall

    return "", [ToolCall(cid, "get_rule", {"rule_id": "A 1.1.2"})]


# Scripts for two questions (q1 allowed, q2 lookup) and 2 repeats, one repeat after the other, concurrency 1.
def per_pair(setup: str) -> list[Any]:
    if setup == "closed_book":
        return [sub("allowed"), sub("not_applicable", short="25 mm")]
    if setup == "single":
        return [get_rule(), sub("allowed"), sub("not_applicable", short="25 mm")]
    if setup == "single_verifier":  # q1: reject, then a revision that changes the verdict; q2: accepted
        return [sub("allowed"), ("", [review("reject", "check rule A 1.1.2")]), get_rule("g2"), sub("not_allowed", cid="s2"),
                sub("not_applicable", short="25 mm"), ("", [review("accept", "fine")])]
    if setup == "single_orchestrator":
        return [("", [routing(["A"])]), get_rule(), sub("allowed"), sub("allowed", cid="m"),
                ("", [routing(["A"])]), sub("not_applicable", short="25 mm"), sub("not_applicable", short="25 mm", cid="m2")]
    if setup == "single_self_consistency":
        return [sub("allowed"), sub("allowed", cid="b"), sub("not_allowed", cid="c"),
                sub("not_applicable", short="25 mm"), sub("not_applicable", short="25.0 mm", cid="d"), sub("not_applicable", short="30 mm", cid="e")]
    raise AssertionError(setup)


OVERRIDES = {"single_orchestrator": {"system": {"parallel_specialists": False, "max_parts": 1}},
             "single_self_consistency": {"system": {"parallel_samples": False}}}
AGENTS = {"closed_book": {"agent"}, "single": {"agent"}, "single_verifier": {"agent", "verifier", "revision"},
          "single_orchestrator": {"router", "specialist:A", "merger"}, "single_self_consistency": {"sample:1", "sample:2", "sample:3"}}


def run(tmp_path: Path, index: RuleIndex, setup: str, qs: list[Question] | None = None) -> tuple[Path, Path]:
    qs = qs or [question("q1"), question("q2", tier=1)]
    bench = write_questions(tmp_path / "qs.jsonl", qs)
    exp = tmp_path / "exp.yaml"
    exp.write_text(yaml.safe_dump({"name": f"t_{setup}", "model": "claude-haiku-5-5", "system": setup, "benchmark": [str(bench)],
                                   "repeats": 2, "concurrency": 1, "overrides": OVERRIDES.get(setup, {})}))
    out = run_experiment(exp, out_root=tmp_path / "runs", llm=FakeLLM(per_pair(setup) * 2), index=index, allow_unfrozen=True)
    assert out is not None
    return out, bench


def records(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


@pytest.mark.parametrize("setup", list(AGENTS))
def test_rescoring_an_unchanged_run_reproduces_its_results_exactly(tmp_path: Path, index: RuleIndex, setup: str) -> None:
    out, _ = run(tmp_path, index, setup)
    info = rescore_run(out)
    original, rescored = records(out / "results.jsonl"), records(out / "results.rescored.jsonl")
    assert len(original) == len(rescored) == 4 and info["records"] == 4 and not any(info["excluded"].values())
    assert rescored == original  # every field, every float: scores, tokens, latency, per-agent tokens, flags, routing, votes
    original_summary = json.loads((out / "summary.json").read_text())
    original_summary.pop("skipped_over_budget")  # a runner-only bookkeeping field, not a result
    assert json.loads((out / "summary.rescored.json").read_text()) == original_summary


@pytest.mark.parametrize("setup", list(AGENTS))
def test_a_run_saves_every_prompt_and_response_it_needs_to_be_rescored_or_audited(tmp_path: Path, index: RuleIndex, setup: str) -> None:
    out, _ = run(tmp_path, index, setup)
    cfg = json.loads((out / "config.resolved.json").read_text())
    assert cfg["trace_schema"] == 2
    for name in ("questions.snapshot.jsonl", "static_rankings.json", "known_rule_ids.json", "prompts.json"):
        assert (out / name).exists() and (out / name).stat().st_size > 0, name
    prompts = json.loads((out / "prompts.json").read_text())
    traces = records(out / "traces.jsonl")
    assert len(traces) == 4
    assert set().union(*({a["agent"] for a in t["agents"]} for t in traces)) == AGENTS[setup]  # a revision only exists after a reject
    for t in traces:
        assert {a["agent"] for a in t["agents"]} <= AGENTS[setup] and t["run"].keys() >= {"format_error", "step_limit_forced", "invalid_submits"}
        for a in t["agents"]:
            assert a["system_sha"] in prompts and a["messages"][0]["role"] == "user" and a["messages"][0]["content"]
        assert t["user_prompt"].startswith("Question: Is ") and t["steps"] and all("params" in s and "content_blocks" in s for s in t["steps"])  # raw responses kept
    assert len(prompts) == {"closed_book": 1, "single": 1, "single_verifier": 2, "single_orchestrator": 3, "single_self_consistency": 1}[setup]
    if setup != "single_orchestrator":  # (the orchestrator's configured prompt is a template; the specialist's text has its part filled in)
        assert cfg["system"]["prompt_text"] in prompts.values()
    else:
        assert any("part A" in text for text in prompts.values())
    snap = records(out / "questions.snapshot.jsonl")
    assert [q["id"] for q in snap] == ["q1", "q2"] and all(q["split"] == "test" and "gold_verdict" in q for q in snap)
    assert set(json.loads((out / "static_rankings.json").read_text())) == {"q1", "q2"}
    assert "A 1.1.1" in json.loads((out / "known_rule_ids.json").read_text())


def test_the_transcripts_contain_what_the_loop_and_the_systems_injected(tmp_path: Path, index: RuleIndex) -> None:
    out, _ = run(tmp_path, index, "single_verifier")
    t = records(out / "traces.jsonl")[0]  # q1, repeat 1: rejected, then revised
    by = {a["agent"]: a["messages"] for a in t["agents"]}
    assert "Submitted answer:" in by["verifier"][0]["content"] and "verdict: allowed" in by["verifier"][0]["content"]  # the review prompt
    assert any(m["role"] == "tool" and "rejected it" in m["content"] and "check rule A 1.1.2" in m["content"] for m in by["revision"])  # feedback
    assert any(m["role"] == "tool" and m["name"] == "get_rule" and "[A 1.1.2]" in m["content"] for m in by["revision"])  # tool result text
    assert t["verification"]["decision"] == "reject" and t["verification"]["verdict_changed"] is True


def test_a_corrected_gold_label_changes_the_rescored_results_and_never_the_originals(tmp_path: Path, index: RuleIndex) -> None:
    out, bench = run(tmp_path, index, "single")
    before = {n: hashlib.sha256((out / n).read_bytes()).hexdigest() for n in ("results.jsonl", "summary.json", "traces.jsonl")}
    assert all(r["verdict_correct"] for r in records(out / "results.jsonl") if r["id"] == "q1")  # the model said allowed, gold allowed
    fixed = write_questions(tmp_path / "fixed.jsonl", [question("q1", verdict="not_allowed"), question("q2", tier=1, gold_answer="30 mm")])
    info = rescore_run(out, benchmark=[fixed], tag="fix1")
    assert info["questions_with_changed_gold_since_the_run"] == ["q1", "q2"] and not any(info["excluded"].values())
    new = {(r["id"], r["repeat"]): r for r in records(out / "results.fix1.jsonl")}
    assert not new[("q1", 1)]["verdict_correct"] and new[("q1", 1)]["verdict_gold"] == "not_allowed"  # same answer, new gold
    assert new[("q2", 1)]["em"] is False  # 25 mm no longer matches the corrected gold answer
    assert json.loads((out / "summary.fix1.json").read_text())["overall"]["verdict_accuracy"]["mean"] == 0.0
    assert before == {n: hashlib.sha256((out / n).read_bytes()).hexdigest() for n in before}  # originals untouched
    rescored_info = json.loads((out / "rescore.fix1.json").read_text())
    assert rescored_info["benchmark_sha256"][str(fixed)] and rescored_info["config_hash"] == json.loads((out / "config.resolved.json").read_text())["config_hash"]


def test_corrected_gold_rule_ids_recompute_recall_from_the_stored_rankings(tmp_path: Path, index: RuleIndex) -> None:
    out, _ = run(tmp_path, index, "single")
    fixed = write_questions(tmp_path / "fixed.jsonl", [question("q1", gold_rule_ids=["EV 1.1.1"]), question("q2", tier=1)])
    rescore_run(out, benchmark=[fixed], tag="ids")
    row = next(r for r in records(out / "results.ids.jsonl") if r["id"] == "q1" and r["repeat"] == 1)
    ranking = json.loads((out / "static_rankings.json").read_text())["q1"]
    assert row["static_recall"]["20"] == (1.0 if "EV 1.1.1" in ranking[:20] else 0.0)
    assert row["strict_recall"] == 0.0 and row["trajectory_recall"] == 0.0  # the model cited / read A 1.1.1 and A 1.1.2, not the new gold


def test_a_question_whose_text_changed_is_excluded_not_silently_rescored(tmp_path: Path, index: RuleIndex) -> None:
    out, _ = run(tmp_path, index, "single")
    edited = write_questions(tmp_path / "edited.jsonl", [question("q1", scenario="A DIFFERENT scenario."), question("q2", tier=1)])
    info = rescore_run(out, benchmark=[edited], tag="text")
    assert set(info["excluded"]["question_text_changed"]) == {"q1"} and {r["id"] for r in records(out / "results.text.jsonl")} == {"q2"}
    gone = write_questions(tmp_path / "gone.jsonl", [question("q2", tier=1)])
    assert set(rescore_run(out, benchmark=[gone], tag="gone")["excluded"]["question_removed"]) == {"q1"}


def test_a_run_from_before_full_traces_cannot_be_rescored(tmp_path: Path) -> None:
    d = tmp_path / "old"
    d.mkdir()
    (d / "config.resolved.json").write_text(json.dumps({"model": {"name": "m", "pricing": {}}, "config_hash": "x"}))
    with pytest.raises(ValueError, match="cannot be rescored"):
        rescore_run(d)


def test_the_report_can_use_rescored_results_and_their_benchmark(tmp_path: Path, index: RuleIndex) -> None:
    out, _ = run(tmp_path, index, "single")
    fixed = write_questions(tmp_path / "fixed.jsonl", [question("q1", verdict="not_allowed"), question("q2", tier=1)])
    rescore_run(out, benchmark=[fixed], tag="fix")
    original = only_split(pick_runs([out]), "test")
    rescored = only_split(pick_runs([out], tag="fix"), "test")
    assert "| 1.000 ± 0.000 |" in main_table(original) and "| 0.000 ± 0.000 |" in main_table(rescored)
    assert load_run(out, "fix").tag == "fix" and load_run(out).tag is None
