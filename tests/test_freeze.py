from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import yaml
from fakes import FakeLLM, submit

import scrutineer.freeze as fz
from scrutineer.agents.systems import System, SystemConfig
from scrutineer.config import load_named
from scrutineer.eval.benchmark import Question
from scrutineer.eval.runner import run_experiment
from scrutineer.freeze import PromptsNotFrozen, check, compute, used_prompts, write_freeze
from scrutineer.retrieval.index import RuleIndex
from scrutineer.verdicts import DEFINITIONS, Verdict


def system(index: RuleIndex, name: str = "single", **override: object) -> System:
    cfg = SystemConfig(**load_named("systems", name, {**override} or None))
    return System(cfg, FakeLLM([]), index)


def test_the_freeze_covers_every_prompt_and_tool_schema_and_is_deterministic(index: RuleIndex) -> None:
    a, b = compute(index), compute(index)
    assert a == b and len(a["frozen_hash"]) == 64
    assert set(a["prompts"]) == {"closed_book", "single", "verifier", "orchestrator", "merger",
                                 *(f"specialist:{p}" for p in ("A", "T", "CV", "EV", "IN", "S", "D"))}
    assert {"submit_answer", "submit_answer:specialist", "submit_review", "submit_routing", "search_rules", "get_rule", "follow_refs",
            *(f"search_rules:restricted:{p}" for p in ("A", "T", "CV", "EV", "IN", "S", "D"))} == set(a["tools"])
    assert len(set(a["prompts"].values())) == len(a["prompts"])  # every prompt hashes differently


def test_a_run_with_unchanged_prompts_matches_the_freeze(index: RuleIndex, tmp_path: Path) -> None:
    path = tmp_path / "freeze.json"
    doc = write_freeze(index, path, commit="abc123")
    assert doc["commit"] == "abc123" and json.loads(path.read_text())["frozen_hash"] == doc["frozen_hash"]
    for name in ("closed_book", "single", "single_verifier", "single_orchestrator", "single_self_consistency"):
        s = check(system(index, name), index, path)
        assert s.ok and s.frozen and not s.global_changed and not s.used_changed, (name, s.explain())
    assert check(None, index, path).ok and check(None, index, path).frozen_commit == "abc123"


def test_missing_freeze_file_is_not_frozen(index: RuleIndex, tmp_path: Path) -> None:
    s = check(system(index), index, tmp_path / "none.json")
    assert not s.frozen and not s.ok and "have not been frozen" in s.explain()


def test_a_changed_prompt_is_detected_in_both_layers(index: RuleIndex, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "freeze.json"
    write_freeze(index, path, commit="x")
    monkeypatch.setitem(DEFINITIONS, Verdict.NOT_SPECIFIED, "a different definition")  # reaches every prompt through the shared source
    s = check(system(index), index, path)
    assert not s.ok and "prompts:single" in s.global_changed and "prompts:closed_book" in s.global_changed
    assert s.used_changed == ["single"] and "differ" in s.explain()


def test_a_changed_tool_schema_is_detected(index: RuleIndex, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "freeze.json"
    write_freeze(index, path, commit="x")
    monkeypatch.setattr(fz, "SUBMIT_ANSWER", replace(fz.SUBMIT_ANSWER, description="Submit it."))
    s = check(system(index), index, path)
    assert not s.ok and s.global_changed == ["tools:submit_answer"] and not s.used_changed


def test_an_experiment_override_that_changes_a_prompt_is_caught_even_when_the_global_hash_matches(index: RuleIndex, tmp_path: Path) -> None:
    path = tmp_path / "freeze.json"
    write_freeze(index, path, commit="x")
    s = check(system(index, "single_orchestrator", max_parts=2), index, path)  # max_parts is written into the router prompt
    assert not s.ok and not s.global_changed and s.used_changed == ["orchestrator"]
    assert set(used_prompts(system(index, "single_orchestrator"))) == {"orchestrator", "merger", *(f"specialist:{p}" for p in
                                                                                                  ("A", "T", "CV", "EV", "IN", "S", "D"))}


# -- the runner ----------------------------------------------------------------------------------------------------
def experiment(tmp_path: Path, name: str, qfile: str = "batch.jsonl") -> Path:
    qs = tmp_path / qfile
    qs.write_text(Question(id="q1", tier=2, question="Is it allowed?", gold_verdict="allowed", gold_answer="x", gold_rule_ids=["A 1.1.1"],
                           source="claude_draft").model_dump_json() + "\n")
    exp = tmp_path / f"{name}.yaml"
    exp.write_text(yaml.safe_dump({"name": name, "model": "claude-haiku-5-5", "system": "closed_book", "benchmark": [str(qs)],
                                   "repeats": 1, "concurrency": 1}))
    return exp


def test_the_runner_refuses_test_split_questions_without_a_matching_freeze(index: RuleIndex, tmp_path: Path) -> None:
    exp = experiment(tmp_path, "refused")
    with pytest.raises(PromptsNotFrozen, match="not been frozen"):
        run_experiment(exp, out_root=tmp_path / "runs", llm=FakeLLM([("", [submit()])]), index=index, freeze_file=tmp_path / "none.json")
    assert not (tmp_path / "runs").exists() or not list((tmp_path / "runs").iterdir())  # no run directory was created


def test_the_runner_runs_when_the_prompts_match_and_records_the_freeze(index: RuleIndex, tmp_path: Path) -> None:
    path = tmp_path / "freeze.json"
    write_freeze(index, path, commit="frozen-commit")
    out = run_experiment(experiment(tmp_path, "ok"), out_root=tmp_path / "runs", llm=FakeLLM([("", [submit()])]), index=index, freeze_file=path)
    assert out is not None
    pf = json.loads((out / "config.resolved.json").read_text())["prompt_freeze"]
    assert pf["ok"] and pf["required"] and not pf["override_used"] and pf["frozen_commit"] == "frozen-commit"
    assert pf["frozen_hash"] == pf["current_hash"]


def test_a_changed_prompt_blocks_the_run_unless_the_override_is_given_and_it_is_logged(
    index: RuleIndex, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "freeze.json"
    write_freeze(index, path, commit="x")
    monkeypatch.setitem(DEFINITIONS, Verdict.NOT_SPECIFIED, "a prompt edit after the freeze")
    exp = experiment(tmp_path, "edited")
    with pytest.raises(PromptsNotFrozen, match="changed since the freeze"):
        run_experiment(exp, out_root=tmp_path / "runs", llm=FakeLLM([("", [submit()])]), index=index, freeze_file=path)
    out = run_experiment(exp, out_root=tmp_path / "runs", llm=FakeLLM([("", [submit()])]), index=index, freeze_file=path, allow_unfrozen=True)
    assert out is not None and "UNFROZEN prompts" in capsys.readouterr().out
    pf = json.loads((out / "config.resolved.json").read_text())["prompt_freeze"]
    assert pf["override_used"] and pf["allow_unfrozen"] and not pf["ok"] and pf["global_changed"]  # the override is on the record


def test_the_dev_split_does_not_need_the_freeze(index: RuleIndex, tmp_path: Path) -> None:
    exp = experiment(tmp_path, "dev", qfile="seed.jsonl")  # every question in seed.jsonl is dev
    out = run_experiment(exp, out_root=tmp_path / "runs", llm=FakeLLM([("", [submit()])]), index=index, freeze_file=tmp_path / "none.json")
    assert out is not None
    pf = json.loads((out / "config.resolved.json").read_text())["prompt_freeze"]
    assert not pf["required"] and not pf["ok"] and not pf["override_used"]  # not frozen, not needed, not an override
