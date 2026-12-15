from __future__ import annotations

from pathlib import Path

import pytest
import yaml

import scrutineer.eval.runner as runner
from scrutineer.agents.systems import SystemConfig
from scrutineer.config import CONFIGS, ROOT, load_named, load_yaml
from scrutineer.eval.estimate import Profile, estimate, per_question, render, setup_key
from scrutineer.eval.runner import ExperimentConfig, run_experiment
from scrutineer.grid import experiments, generate
from scrutineer.llm.base import ModelConfig, Pricing

GRID = load_yaml(CONFIGS / "grid.yaml")
CELLS = experiments(GRID)


def test_the_committed_grid_files_are_what_the_generator_writes() -> None:
    files = generate()
    out = CONFIGS / "experiments"
    assert {p.name for p in out.glob("grid_*.yaml")} == set(files)  # nothing stale, nothing missing
    for name, text in files.items():
        assert (out / name).read_text() == text, f"{name} is out of date: run python scripts/make_grid.py"


def test_the_grid_matches_the_target_plan() -> None:
    api, local = GRID["groups"]["api"], GRID["groups"]["local"]
    assert api["models"] == ["claude-sonnet-5-5", "claude-haiku-5-5"]
    assert local["models"] == ["qwen3.5-27b-awq-think", "qwen3.5-27b-awq-nothink", "qwen3.5-9b-awq-think"]
    assert api["passes"] == {"all": {"repeats": 3, "setups": ["closed_book", "single", "single_verifier", "single_orchestrator",
                                                              "single_high_effort"]}}
    # local: a first pass with the three cheap setups at 2 repeats, orchestrator and self-consistency as a second pass
    assert local["passes"]["first"] == {"repeats": 2, "setups": ["closed_book", "single", "single_verifier"]}
    assert local["passes"]["second"]["setups"] == ["single_orchestrator", "single_self_consistency"]
    assert len(CELLS) == 2 * 5 + 3 * 5 + 2 * 5  # api, local (vLLM) and the two home models
    assert all(c["statuses"] == ["verified"] for c in CELLS.values())  # drafts can never run in the grid
    for c in CELLS.values():
        home = c["model"].startswith("ollama")
        assert c["repeats"] == (3 if c["model"].startswith("claude") else (2 if "4b" in c["model"] else 1) if home else 2), c["name"]
        if home:
            assert c["stage"] == {"single_orchestrator": "multi", "single_self_consistency": "control"}.get(c["setup"], "core"), c["name"]
        else:
            assert c["stage"] == ("all" if c["model"].startswith("claude") else ("first" if c["setup"] in
                                  ("closed_book", "single", "single_verifier") else "second")), c["name"]


def test_the_home_groups_run_the_two_small_qwen_sizes_through_ollama_one_request_at_a_time() -> None:
    from scrutineer.gridrun import all_cells, select

    small, big = GRID["groups"]["home_4b"], GRID["groups"]["home_9b"]
    assert small["models"] == ["ollama-qwen3.5-4b-think"] and big["models"] == ["ollama-qwen3.5-9b-think"]
    for g in (small, big):
        assert g["concurrency"] == 1 and g["budget_usd"] is None
        assert [(k, v["setups"]) for k, v in g["passes"].items()] == [
            ("core", ["closed_book", "single", "single_verifier"]), ("multi", ["single_orchestrator"]),
            ("control", ["single_self_consistency"])]  # cheap setups first, the compute control last
    a, b = (ModelConfig(**load_named("models", n)) for n in (small["models"][0], big["models"][0]))
    assert a.server == b.server == "ollama" and a.thinking is True and b.thinking is True  # same server, thinking on in both
    assert a.sampling == b.sampling and a.context_window == b.context_window == 32768  # recommended sampling, same window
    assert a.model_id == "qwen3.5:4b" and b.model_id == "qwen3.5:9b" and a.checkpoint and b.checkpoint
    assert all(c.group.startswith("home_") for c in select(all_cells(), stage="core") if "ollama" in c.model)
    assert len(select(all_cells(), group="home_4b")) == 5 and len(select(all_cells(), group="home_9b", stage="multi")) == 1


def test_both_qwen_sizes_use_the_same_pinned_4bit_awq_build_method() -> None:
    cfgs = {n: ModelConfig(**load_named("models", n)) for n in GRID["groups"]["local"]["models"]}
    for n, m in cfgs.items():
        assert m.checkpoint and m.checkpoint_revision and len(m.checkpoint_revision) == 40, n  # exact repo and commit
        assert m.quantization and "4-bit AWQ" in m.quantization and "QuantTrio" in m.quantization, n
        assert m.checkpoint.startswith("QuantTrio/") and m.checkpoint.endswith("-AWQ"), n
    big, nothink, small = cfgs["qwen3.5-27b-awq-think"], cfgs["qwen3.5-27b-awq-nothink"], cfgs["qwen3.5-9b-awq-think"]
    assert (big.checkpoint, big.checkpoint_revision) == (nothink.checkpoint, nothink.checkpoint_revision)  # one checkpoint, both modes
    assert big.thinking is True and nothink.thinking is False and small.thinking is True  # small model: thinking on
    assert big.checkpoint != small.checkpoint and big.model_id != small.model_id
    assert big.context_window == nothink.context_window == small.context_window
    assert len({tuple(c["benchmark"]) for c in CELLS.values()}) == 1  # the benchmark list is set in one place


def test_every_cell_loads_with_existing_model_system_and_benchmark_files() -> None:
    for name, c in CELLS.items():
        exp = ExperimentConfig(**load_yaml(CONFIGS / "experiments" / f"{name}.yaml"))
        model = ModelConfig(**load_named("models", exp.model, exp.overrides.get("model")))
        system = SystemConfig(**load_named("systems", exp.system, exp.overrides.get("system")))
        assert exp.setup == c["setup"] and all((ROOT / p).exists() for p in exp.benchmark)
        assert (model.provider == "anthropic") == (exp.model.startswith("claude")), name
        if exp.setup == "single_high_effort":
            assert model.effort == "high" and system.type == "single" and exp.overrides == {"model": {"effort": "high"}}
        if exp.setup == "single_self_consistency":
            assert system.type == "single_self_consistency" and model.provider == "openai_compat"
        if model.provider == "anthropic":
            assert exp.budget_usd and model.effort in ("medium", "high")  # an API run always has a spend cap and a pinned effort
        else:
            assert exp.budget_usd is None and model.context_window and model.thinking is not None


def test_concurrency_keeps_the_api_peak_at_four_calls() -> None:
    for name, c in CELLS.items():
        if c["model"].startswith("claude"):
            assert runner.peak_simultaneous_calls(ExperimentConfig(**load_yaml(CONFIGS / "experiments" / f"{name}.yaml"))) == 4, name


# -- estimates -------------------------------------------------------------------------------------------------------
PROFILES = {"single": Profile(10_000, 1_000, 3.0, "runX"), "single_orchestrator": Profile(40_000, 2_500, 8.0, "runY")}


def api_model(**kw: object) -> ModelConfig:
    base = dict(name="m", provider="anthropic", model_id="m", pricing=Pricing(input=2.0, output=10.0))
    return ModelConfig(**{**base, **kw})  # type: ignore[arg-type]


def local_model(**kw: object) -> ModelConfig:
    base = dict(name="l", provider="openai_compat", model_id="l", base_url="http://x/v1", context_window=8192, max_tokens=2048,
                est_output_tok_s=50.0, est_prefill_tok_s=2000.0)
    return ModelConfig(**{**base, **kw})  # type: ignore[arg-type]


def test_api_cost_is_tokens_times_prices_and_flags_a_cap_that_is_too_low() -> None:
    e = estimate(10, 3, "single", 3, api_model(), 4, 100.0, PROFILES)
    assert e is not None and e["runs"] == 30 and e["input_tokens"] == 300_000 and e["output_tokens"] == 30_000
    assert e["cost_usd"] == pytest.approx(300_000 * 2.0 / 1e6 + 30_000 * 10.0 / 1e6) and not e["over_budget"]
    low = estimate(10, 3, "single", 3, api_model(), 4, 0.5, PROFILES)
    assert low is not None and low["over_budget"]
    text = render(low, "single")
    assert "UNVERIFIED prices" in text and "WARNING" in text and "runs beyond $0.50 would be skipped" in text
    assert "UNVERIFIED" not in render(estimate(10, 3, "single", 3, api_model(pricing_verified=True), 4, None, PROFILES), "single")


def test_self_consistency_is_k_times_single_and_the_output_multiplier_applies() -> None:
    sc = per_question("single_self_consistency", 3, PROFILES)
    assert sc is not None and (sc.input_tokens, sc.output_tokens, sc.llm_calls) == (30_000, 3_000, 9.0)
    assert per_question("single_self_consistency", 3, {}) is None
    e = estimate(10, 1, "single", 3, local_model(est_output_multiplier=2.0), 4, None, PROFILES)
    assert e is not None and e["output_tokens"] == 10 * 1_000 * 2.0 and "multiplier" in render(e, "single")


def test_local_runtime_uses_config_speeds_and_says_it_is_unmeasured() -> None:
    e = estimate(10, 1, "single", 3, local_model(), 4, None, PROFILES)
    assert e is not None
    seconds = 10 * 10_000 / 2000.0 + 10 * 1_000 / 50.0
    assert e["single_stream_hours"] == pytest.approx(seconds / 3600) and e["hours_at_concurrency_if_linear"] == pytest.approx(seconds / 3600 / 4)
    assert "UNMEASURED" in render(e, "single") and "cost" not in e
    none = estimate(10, 1, "single", 3, local_model(est_output_tok_s=None), 4, None, PROFILES)
    assert none is not None and "runtime_note" in none and "est_output_tok_s" in render(none, "single")


def test_a_setup_without_a_measured_profile_is_reported_not_guessed() -> None:
    assert estimate(10, 1, "single_verifier", 3, api_model(), 4, None, PROFILES) is None
    assert "no measured profile" in render(None, "single_verifier")


def test_setup_key_resolution() -> None:
    assert setup_key("single_high_effort", "single", None) == "single_high_effort"
    assert setup_key(None, "single", "high") == "single_high_effort" and setup_key(None, "single", "medium") == "single"
    assert setup_key(None, "single_verifier", "high") == "single_verifier"


def test_dry_run_prints_the_plan_and_the_estimate_without_calling_anything(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    class FakeQuestion:
        effective_split = "test"

    monkeypatch.setattr(runner, "select_questions", lambda exp: [FakeQuestion()] * 7)  # no benchmark needed
    monkeypatch.setattr(runner, "build_llm", lambda cfg: pytest.fail("a dry run must not build an LLM"))
    out_none = run_experiment(CONFIGS / "experiments" / "grid_claude-haiku-5-5_single.yaml", dry_run=True)
    text = capsys.readouterr().out
    assert out_none is None and "7 questions x 3 repeats = 21 runs" in text and "estimate (token profile measured on claude-haiku-5-5 in" in text and "a proxy for this model" not in text
    assert "cost: $" in text and "UNVERIFIED" not in text  # the Claude prices were checked against the price page on 2026-12-14
    if (CONFIGS.parent / "data" / "rulebook.db").exists():  # the dry run also reports the prompt freeze
        assert "prompt freeze:" in text and "7 of these questions are test split" in text
    run_experiment(CONFIGS / "experiments" / "grid_qwen3.5-27b-awq-think_single_self_consistency.yaml", dry_run=True)
    text = capsys.readouterr().out
    assert "runtime" in text and "peak simultaneous API calls ~ 6" in text and "UNMEASURED multiplier of 1.2" in text
    assert "a proxy for this model" in text  # the local models have no profile of their own: the default model's is used


def test_grid_plan_totals_a_pass_from_the_same_estimator_as_dry_run(monkeypatch: pytest.MonkeyPatch) -> None:
    from scrutineer.grid import plan

    monkeypatch.setattr(runner, "select_questions", lambda exp: [object()] * 10)
    cells, totals = plan("first")
    assert len(cells) == 9 and {c["stage"] for c in cells} == {"first"} and all(c["local"] for c in cells)
    (t,) = totals
    assert t["stage"] == "first" and t["cells"] == 9 and t["runs"] == 9 * 10 * 2 and t["missing"] == 0
    assert t["hours"] == pytest.approx(sum(c["estimate"]["single_stream_hours"] for c in cells)) and t["cost_usd"] == 0.0
    cells_all, totals_all = plan()
    assert len(cells_all) == 35 and {(t["local"], t["stage"]) for t in totals_all} == {(False, "all"), (True, "first"), (True, "second"), (True, "core"),
                                                                                  (True, "multi"), (True, "control")}
    api = next(t for t in totals_all if not t["local"])
    assert api["cost_usd"] == pytest.approx(sum(c["estimate"]["cost_usd"] for c in cells_all if not c["local"])) and api["runs"] == 10 * 10 * 3


def test_profiles_are_per_model_with_the_default_model_as_the_fallback(tmp_path: Path) -> None:
    from scrutineer.eval.estimate import load_profiles

    f = tmp_path / "estimates.yaml"
    f.write_text(yaml.safe_dump({"default_model": "a", "profiles": {
        "a": {"single": {"input_tokens": 100, "output_tokens": 10, "llm_calls": 3, "run": "ra"},
              "closed_book": {"input_tokens": 5, "output_tokens": 5, "llm_calls": 1, "run": "ra"}},
        "b": {"single": {"input_tokens": 60, "output_tokens": 4, "llm_calls": 2, "run": "rb"}}}}))
    for_b = load_profiles(f, "b")
    assert (for_b["single"].input_tokens, for_b["single"].model, for_b["single"].source) == (60, "b", "rb")  # b's own measurement
    assert (for_b["closed_book"].input_tokens, for_b["closed_book"].model) == (5, "a")  # not measured on b: the default's, as a proxy
    assert load_profiles(f, "other")["single"].input_tokens == 100 and load_profiles(f)["single"].model == "a"
    assert load_profiles(tmp_path / "missing.yaml", "b") == {}
    e = estimate(10, 1, "single", 3, api_model(model_id="b"), 4, None, for_b)
    assert e is not None and e["profile_model"] == "b" and "a proxy" not in render(e, "single")
    e2 = estimate(10, 1, "closed_book", 3, api_model(model_id="b"), 4, None, for_b)
    assert e2 is not None and "a proxy for this model" in render(e2, "closed_book")
