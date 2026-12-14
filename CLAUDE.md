# CLAUDE.md

Guidance for Claude Code when working in this repository.

## What this is
`scrutineer` is a public research repo for a TDDE13 (Multi-Agent Systems, LiU) course report that may become a
workshop paper. It compares single-agent and multi-agent LLM setups on questions about the Formula Student
rulebook (FS Rules 2027 v1.1, `rulebook_version = "FS-2027-v1.1"`), using retrieval over the rulebook.

Setups: `closed_book` (no retrieval), `single` (one agent with retrieval tools), `single_verifier` (single +
verifier), `orchestrator` (router + one specialist per rulebook part). Each runs with Claude (Anthropic API)
and local open-weight models (OpenAI-compatible endpoint: vLLM / llama.cpp). All setups, the Anthropic and the local adapters and the full experiment grid are built and the benchmark is verified; the first
test runs wait for the prompt freeze.

## Hard rules (this repo is public)
- **Never commit rulebook text or the PDF.** `data/` and `runs/` are gitignored; so are `*.pdf` and `.env`.
  Benchmark gold answers are paraphrases or short values, not copied rule text.
- **No Apex/LiUFS material**: no wiki content, internal URLs, hostnames, credentials, user data or Google Drive
  code. Code adapted from the Apex assistant is copied in, never imported or linked.
- **Secrets only from environment variables** (`.env.example` documents them; `.env` is gitignored).
- **Never mark a benchmark question `status: verified`.** Only the human author verifies gold labels.

## Conventions
- Python >= 3.12, fully typed (mypy strict), `pyproject.toml`, minimal dependencies.
- A run is fully described by one experiment config (`configs/experiments/*.yaml`) that references a model
  config and a system config. Adding a model or setup should only require a new config file.
- Temperature 0 is the default in every Claude model config, but **local models are the exception**: they use the sampling the
  model's authors recommend (`sampling:` in the model config), never temperature 0, and no seed is sent, so repeats differ.
  Anthropic's API rejects `temperature` (verified 2026-12-01 on
  claude-haiku-5-5 and claude-sonnet-5-5: 400 "Extra inputs are not permitted"),
  so the Anthropic adapter omits it unless `send_temperature: true` is set and logs `temperature_sent` per call;
  the OpenAI-compatible adapter sends it. Because Claude runs are therefore not deterministic, every setup is run
  3 times by default and results are reported as mean and spread.
- Claude prices in the model configs were checked against the Anthropic pricing page on 2026-12-14 (`pricing_verified: true`; Haiku's
  over-100k-prompt tier is not modelled, our largest prompt is ~26k). Claude configs set `thinking_display: summarized`: without it the
  API returns thinking blocks with empty text, so the reasoning would be missing from the traces (display only, no token difference).
- Every Claude config pins `effort: medium` (thinking cannot be disabled on these models). Thinking tokens are
  billed and returned as output tokens, so `output_tokens` in traces, metrics and cost already include them.
  Compute-matched variants (e.g. a single agent at `effort: high`, see `seed_single_high_effort_*.yaml`) are
  experiment `overrides` or new configs, never code changes.
- Every run logs prompts, outputs, tool calls, token counts, latency, `temperature_sent`, the answering model
  and a hash of the resolved config (including prompt files, DB hash, embedding revision and git commit).
- Index text gets glossary expansions appended per rule (`expand_abbreviations`, index side only; rule text and
  queries are untouched). Changing it means re-running `scripts/build_index.py`.
- The same embedding model (`intfloat/e5-base-v2`, pinned revision, `query: ` / `passage: ` prefixes) and
  retrieval settings are used for every setup and model.
- Answer format: every setup ends with a `submit_answer` tool call (JSON-in-text fallback) carrying
  `verdict`, `answer`, `short_answer` (bare value with unit for lookups; tier-1 exact match scores it after
  unit/whitespace normalisation, contains-match is secondary) and `cited_rule_ids`. Format errors are
  logged, never silently scored; verdict accuracy is reported with format errors counted as wrong, excluding them,
  and the format-error rate alongside.
- Benchmark `source` is `claude_draft` for questions Claude drafted and `author` for the human author's. Per-question
  `changed_direct` / `changed_via_ancestor` are derived from the changelog by script; the memorization analysis
  uses `changed_direct`.
- Metrics: verdict accuracy, rule-ID precision/recall (strict and lenient; lenient accepts a parent exactly one
  level up), retrieval recall@k against `gold_rule_ids`, tier-1 normalized exact match, tokens, cost, latency.
- Commits: Conventional Commits (`type(scope): description`), one logical unit per commit, imperative, subject
  under 72 chars. **No `Co-Authored-By` or other AI attribution lines.** Do not push.

- `single_verifier`: the verifier never gets `search_rules` (enforced when the system is built), a rejected answer
  gets exactly one revision that is never re-verified, and the first answer is always kept and scored next to the
  final one. `System(debug_force_reject=...)` exists only for `scripts/ask.py --force-reject`; never set it from
  configs or the runner.
- `single_orchestrator`: the router and the merger have no retrieval tools; a specialist's `search_rules` is restricted
  to its part while `get_rule`/`follow_refs` cross parts; the merger sees specialists' answers and cited rule text,
  never traces. Specialists run concurrently and latency is always wall-clock. A specialist says it found nothing
  with `relevant_rules_found: false` (no verdict), never with a `not_specified` verdict. Every prompt carries the same verdict definitions (`verdicts.py`; a test covers all prompts).
- The labeler agent (`.claude/agents/rule-labeler.md`) must stay blind to the draft labels: its sandbox is the allow-list
  in `.claude/hooks/labeler_guard.py` (fail closed, tested). Never widen it to `benchmark/`, `data/review_seed*.md`,
  `data/labels_*` or `runs/`. Its evidence quotes live in `data/` only; the benchmark file gets categories, never
  quotes. It never edits gold fields or status.
- New questions are drafted in separate batch files (`benchmark/questions/batch<N>.jsonl`, ids `b<N>-t<tier>-<nn>`),
  from seeded slots, and must pass `scripts/check_drafts.py` before assembly. Labeler runs for a batch always pass
  `--questions`, `--reserved-file` and `--out` for that batch; a batch run can never touch the seed or reserved ids.
- Text overrides for garbled tables/formulas live in `data/table_overrides.yaml` (rule text: never commit it); only
  `reviewed: true` entries apply.

- Local models (`provider: openai_compat`: vLLM, llama.cpp, Ollama) need an explicit `context_window`; the adapter refuses a
  call whose prompt + `max_tokens` cannot fit and the run records an error. Host names live in `.env`
  (`base_url_env`), never in configs. The tool list is identical on every call of a conversation (Anthropic rejects replayed
  thinking blocks otherwise), so the step limit is enforced by a message, not by removing tools.
- Questions have a `split`: `dev` (all of `seed.jsonl`, which the system was tuned on) or `test` (everything else); the
  loader derives it from the file and `effective_split` returns it; it is not written into files by the tools. Main report
  tables and the figure are **test-only**; `dev_vs_test` compares. Never tune prompts or definitions against test results.
- The local models are 4-bit AWQ builds (QuantTrio) of Qwen3.5-27B and Qwen3.5-9B, pinned by checkpoint, commit sha and
  quantisation in their model configs; keep both sizes on the same quantisation method.
- **Prompt freeze:** before test-split runs, `scripts/freeze_prompts.py` records the commit, the hash of every rendered prompt and
  tool schema and the index fingerprint in `configs/prompt_freeze.json`; the runner refuses test-split questions when the prompts or
  the index differ (rebuild the index BEFORE freezing; override:
  `--allow-unfrozen`, logged in the run). Never edit a prompt, a verdict definition or an answer schema after the freeze without
  refreezing deliberately and saying so; tune only against the dev split.
- Every run saves all prompts, responses and data needed to recompute its results (`trace_schema` 2: full agent transcripts,
  raw responses, question snapshot, stored retriever rankings); never delete or edit anything in `runs/`. When a benchmark
  label is corrected, **rescore** (`scripts/rescore.py`), do not re-run; only a changed question *text* needs a new run.
  Changing what a run saves means bumping `TRACE_SCHEMA` and keeping `tests/test_rescore.py` (byte-identical rescoring for
  every setup) green.
- The experiment grid is `configs/grid.yaml`; `configs/experiments/grid_*.yaml` are generated by `scripts/make_grid.py`
  (never edited by hand; a test checks they are current) and only `verified` questions run. `single_high_effort` and
  `single_self_consistency` are the compute-matched baselines (Claude / local). `report/` (gitignored) holds the tables,
  figure and failure export. `--dry-run` estimates come from measured Haiku profiles (`configs/estimates.yaml`): a proxy.
- `mypy src` must pass (strict); it did not before 2026-12-09, when 33 errors were fixed.

## Scope of the corpus
(Evaluation set: `not_specified` appears only as **deferral** questions, where the rulebook itself says the matter is defined in
the Event Handbook (`batch3.jsonl`); ambiguity-based `not_specified` questions were converted to definite verdicts, since genuine
ambiguity was too rare and subjective. The seed (dev split, verified) has three such deferral questions. The models may still answer `not_specified`:
`not_specified_recall` and `abstention_rate_on_definite` report how well they use it.)

The rules PDF only. FAQs, the Event Handbook and official announcements are excluded. Verdicts: `allowed` means the
rules explicitly permit it or no rule forbids it and every applicable rule is satisfied; `not_allowed` means a rule or
an applicable rule's intent (A 3.5.1) forbids it or is violated; `not_specified` means the rules themselves leave
the deciding value, deadline, form or procedure to the Event Handbook or another document outside the rulebook (A 3.1.3-3.1.4)
and do not state it; ambiguous wording, conflicting rules and questions of intent are decided with the best-supported reading
(`allowed` / `not_allowed`).
The definitions live in `src/scrutineer/verdicts.py` and are shared by prompts, labels and scorer.

## Layout
```
configs/{models,systems,experiments}/   YAML
src/scrutineer/rulebook/    PDF -> rules (id, parent, text, refs) in SQLite
src/scrutineer/retrieval/   embeddings, hybrid search, agent tools (search_rules, get_rule, follow_refs)
src/scrutineer/llm/         one interface; anthropic.py (openai_compat.py in phase 2)
src/scrutineer/agents/      single, verifier, orchestrator, specialists, prompts/
src/scrutineer/eval/        runner, metrics, cost tracking
benchmark/                  schema.json, questions/*.jsonl, README (labelling guidelines)
scripts/                    build_index, run_experiment, analyze
tests/
```

## Commands
```bash
uv venv && source .venv/bin/activate
uv pip install -e ".[embed,dev]"
python scripts/build_index.py            # data/FS_Rules_2027_v1.1.pdf -> data/rulebook.db + quality report
python scripts/run_experiment.py configs/experiments/<name>.yaml
python scripts/analyze.py runs/<run_id>
pytest && mypy src
```
