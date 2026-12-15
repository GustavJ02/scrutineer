# scrutineer

Does splitting a rulebook question across several LLM agents beat one agent with good retrieval tools?
`scrutineer` compares single-agent and multi-agent setups on questions about the **Formula Student Rules 2027
(v1.1)**, with Claude and with local open-weight models. It is a TDDE13 (Multi-Agent Systems, Linköping
University) course project.

## Setups
| setup | description |
|---|---|
| `closed_book` | model answers with no retrieval (memorized knowledge) |
| `single` | one tool-using agent with `search_rules`, `get_rule`, `follow_refs` |
| `single_verifier` | `single` plus a verifier that checks the answer and cited rules against rule text |
| `single_orchestrator` | routes to specialist agents, one per rulebook part (T, EV, IN, ...) and combines answers |
| `single_high_effort` | compute control for Claude: the plain `single` agent with the model's `effort` raised to `high` (config only) |
| `single_self_consistency` | compute control for local models: `single` run k = 3 times, majority vote on the verdict (tier-1: on the normalised short answer) |

Status: all setups, the Anthropic and the local (vLLM / llama.cpp / Ollama) adapters, the eval runner, the report script
and the full experiment grid (`configs/grid.yaml`) are built. No grid experiment has been run yet: the benchmark labels
are being verified first.

## The rulebook is not included
The rulebook text is copyrighted and is **never committed**. Download **FS_Rules_2027_v1.1.pdf** from the
official Formula Student Rules page and place it at `data/FS_Rules_2027_v1.1.pdf` (`data/` is gitignored).
Benchmark questions reference rules only by id (e.g. `T 11.8.3`) and paraphrase gold answers.

## Setup
Requires Python >= 3.12 and `pdftotext` (poppler-utils).
```bash
uv venv && source .venv/bin/activate
uv pip install -e ".[embed,dev]"
cp .env.example .env        # add ANTHROPIC_API_KEY
python scripts/build_index.py
python scripts/run_experiment.py configs/experiments/<name>.yaml --dry-run   # plan + token/cost/runtime estimate, no calls
python scripts/run_experiment.py configs/experiments/<name>.yaml
python scripts/analyze.py runs/<run_id>
python scripts/report.py runs/<run_a> runs/<run_b> ...                        # tables, LaTeX, figure, failure export
```

## The experiment grid
`configs/grid.yaml` is the one place that defines the study; `python scripts/make_grid.py` writes one experiment config per
cell to `configs/experiments/grid_<model>_<setup>.yaml` (committed; a test fails when they are out of date). The benchmark
list is set once, and only `verified` questions run.

| model | setups | repeats | compute control |
|---|---|---|---|
| `claude-sonnet-5-5`, `claude-haiku-5-5` (API) | closed_book, single, single_verifier, single_orchestrator, single_high_effort | 3 | single_high_effort |
| `qwen3.5-27b-awq-think`, `qwen3.5-27b-awq-nothink` (local, one checkpoint, thinking switched per request) | **first pass:** closed_book, single, single_verifier; **second pass:** single_orchestrator, single_self_consistency | 2 | self-consistency |
| `qwen3.5-9b-awq-think` (local, small, thinking on) | same | 2 | self-consistency |

The local grid runs in two passes (`stage: first` / `second` in the generated configs). Both passes use 2 repeats so that
every local cell has the same n; a later extra repeat would be a separate run that the report cannot merge into a cell.
`python scripts/grid_plan.py [--stage first]` totals each pass. Claude cannot be set to temperature 0 (the API rejects it),
local models use the sampling their authors recommend (not temperature 0), so repeats differ in both cases.

**Dev and test split.** `split` is a question field: `dev` = the seed questions (the system's prompts, verdict definitions
and retrieval were tuned while looking at them), `test` = everything else. It is derived from the file (`seed.jsonl` is dev)
unless a question states it, and is never written into question files by the tools. `report.py` shows the **test split
only** in the main table, the per-tier table and the figure, plus `dev_vs_test` (the same metrics on both, a large gap means
tuning to dev). Seed questions only run once they are `verified`. `--dry-run` prints, per cell, the runs, the
expected input/output tokens and LLM calls, the cost (API, from the config prices, **unverified**) or the runtime (local),
and warns when the estimate exceeds the cell's `budget_usd`. The token profile comes from *measured* Haiku runs
(`configs/estimates.yaml`, regenerate with `scripts/make_estimates.py`), so it is a proxy for other models: Sonnet's tokens
may differ, and the local decode/prefill speeds and the output-token multiplier in the model configs are unmeasured guesses
until the first local smoke run.

## Local models
`llm/openai_compat.py` talks to **vLLM** and **llama.cpp** (`/v1/chat/completions`) and to **Ollama** (its native
`/api/chat`, because the OpenAI-compatible endpoint cannot set the context size or switch thinking off; checked on Ollama
0.40.4). No SDK, standard library only. Per model config: `server`, `base_url` (override with `base_url_env`, so no host
name is committed), an explicit `context_window`, `thinking` (true/false/unset), `sampling`, `extra_body`.

- **Context guard.** The context window is never guessed. Before every call the prompt is estimated (characters per token,
  tightened from the counts the server reports) and the call is refused when prompt + `max_tokens` cannot fit; vLLM's own
  400 for an over-long prompt is reported the same way. Ollama truncates an over-long prompt silently, so only the estimate
  can keep that out of a run. A refused call ends the question with an error (counted in `api_error_rate`), never with a
  quietly degraded answer.
- **Thinking.** vLLM / llama.cpp: `chat_template_kwargs.enable_thinking` (key configurable); Ollama: `think`. Reasoning text is
  logged in the trace and never sent back. `output_tokens` is the server's completion count, which includes thinking.
- **Models.** Qwen3.5-27B (dense) serves both thinking modes from one checkpoint; Qwen3.5-9B is the small model of the
  same family. **Both are the same kind of build, QuantTrio's 4-bit AWQ**, so the size comparison is not confounded by the
  quantisation (these are community builds, not official Qwen releases: say so in the report). The model configs record the
  exact checkpoint, its commit sha and the quantisation (`checkpoint`, `checkpoint_revision`, `quantization`), and they are
  part of the run's config hash:

  | config | checkpoint | revision | Hub size |
  |---|---|---|---|
  | `qwen3.5-27b-awq-think`, `qwen3.5-27b-awq-nothink` | `QuantTrio/Qwen3.5-27B-AWQ` | `56f41874389615226dcd849ded92261a0286ff59` | 21.9 GB |
  | `qwen3.5-9b-awq-think` | `QuantTrio/Qwen3.5-9B-AWQ` | `938f8e3ef86c9d1e9bec3705e149694c172592f1` | 12.4 GB |

  (revisions and sizes from the Hugging Face API, 2026-12). Alternative with a much lower decode cost: Qwen3.5-35B-A3B (MoE,
  3B active; no official quantisation). The sampling values are those on the model cards (checked 2026-12), including
  `presence_penalty` 1.5, which should be checked on the first smoke run against JSON tool-call damage.

Setup on the GPU machine (32 GB; commands only, nothing is downloaded by the repo). The official `Qwen/Qwen3.5-27B-FP8` has
about 28 GB of weights, too large next to a KV cache. The 27B AWQ is still **21.9 GB on the Hub, which leaves little room on
a 32 GB card**: if vLLM runs out of KV-cache memory at 64k context and 4 concurrent questions, lower `concurrency` in
`configs/grid.yaml` first, then try `--kv-cache-dtype fp8`, then the window (keeping `context_window` equal):
```bash
python -m venv vllm-env && source vllm-env/bin/activate && pip install vllm      # a release with Qwen3.5 support
hf download QuantTrio/Qwen3.5-27B-AWQ --revision 56f41874389615226dcd849ded92261a0286ff59
vllm serve QuantTrio/Qwen3.5-27B-AWQ --revision 56f41874389615226dcd849ded92261a0286ff59 --served-model-name qwen3.5-27b \
    --port 8000 --max-model-len 65536 --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder \
    --gpu-memory-utilization 0.92
# the small model (stop the 27B server first, or use another port):
vllm serve QuantTrio/Qwen3.5-9B-AWQ --revision 938f8e3ef86c9d1e9bec3705e149694c172592f1 --served-model-name qwen3.5-9b \
    --port 8000 --max-model-len 65536 --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder
```
`--max-model-len` must equal `context_window` in the model config (the adapter checks it against the server). 64k because the largest agent prompt measured so far is ~26k tokens (Claude's tokenizer; Qwen's will differ) and
thinking mode reserves 12k for output; if the 27B does not fit with that window and the KV cache for 4 concurrent
questions, lower `concurrency` in `configs/grid.yaml` first, then the window (and keep both numbers equal). On the machine
that runs the experiments, put the server address in `.env` (gitignored) and smoke-test before any run:
```bash
echo 'SCRUTINEER_LOCAL_BASE_URL=http://<gpu-host>:8000/v1' >> .env     # or an ssh tunnel: ssh -L 8000:localhost:8000 <gpu-host>
python scripts/ask.py "Minimum wall thickness of the main hoop, steel tubing?" --model qwen3.5-27b-awq-nothink --system single
python scripts/ask.py "Minimum wall thickness of the main hoop, steel tubing?" --model qwen3.5-27b-awq-think --system single
python scripts/run_experiment.py configs/experiments/grid_qwen3.5-27b-awq-think_single.yaml --limit 3 --repeats 1
```
llama.cpp (`llama-server -m <gguf> --jinja -c 32768 --port 8000`, `server: llama_cpp` via an override) and Ollama are supported by
the adapter but only the Ollama path has been run (qwen3:4b / qwen3.5:9b on a 4 GB laptop GPU, for plumbing only).

## Prompt freeze
The prompts, the verdict definitions and the answer schemas were tuned while the seed (dev) questions were being looked at. Before
the test split is run they are frozen: `python scripts/freeze_prompts.py` renders every prompt exactly as a run would send it (the
router with the real parts overview, the specialist once per part), hashes each prompt and each tool schema and the whole set, and
writes them, the **index fingerprint** and the git commit to `configs/prompt_freeze.json` (commit that file; the script refuses
while a prompt-relevant file has uncommitted changes). From then on `run_experiment.py` refuses to run **any experiment that
includes test-split questions** unless the prompts it would send match the frozen ones (both the global hash, covering any prompt
or tool schema anywhere, and this run's own prompts, which also catches an experiment override that changes a prompt, for example
`max_parts`) **and** the index it would use has the frozen fingerprint (rulebook PDF, embeddings, retrieval settings, table
overrides; rebuilding the index after the freeze changes what retrieval returns). Dev-only runs are not affected. `--allow-unfrozen` overrides the refusal; the override is recorded in the run's `config.resolved.json`
(`prompt_freeze.override_used`), printed as a warning, and listed by `report.py`. `freeze_prompts.py --check` compares the current
prompts and index with the freeze, and `--dry-run` reports the status. Refreezing is a deliberate act: do it once, before the test
runs start, and say so in the report.

Order of work before the test runs: finish the table overrides (`data/table_overrides.yaml`) → rebuild the index and compare recall
(`scripts/build_index.py`, `scripts/recall_check.py --compare ...`) → Haiku rehearsal on the verified seed (dev split) → review →
`scripts/freeze_prompts.py` (records the rebuilt index) → test runs. Anything that changes the index or a prompt after the freeze
blocks test runs until it is refrozen on purpose.

## Saving everything, rescoring instead of re-running
Every run directory under `runs/` keeps all it needs to recompute its results without calling a model again:
the rendered system prompts (`prompts.json`, by hash), every agent's full conversation (`traces.jsonl` → `agents`: user
prompt, each reply, tool call and tool result, injected notices such as the step-limit message or a revision's feedback),
every raw response including thinking blocks (`steps[].content_blocks`), the tokens, latencies and request parameters, what
each setup logged (verification, routing, votes), the exact questions of the run (`questions.snapshot.jsonl`), the
retriever's top-20 per question (`static_rankings.json`, so recall can be recomputed for any gold) and the index's rule ids.
If a benchmark label turns out wrong later:
```bash
python scripts/rescore.py runs/<run> ... --benchmark benchmark/questions/*.jsonl --tag fixed   # no model is called
python scripts/report.py runs/<run> ... --rescored fixed
```
Thinking: Claude's thinking blocks are stored too (`steps[].content_blocks`, with the opaque signature). The API returns their text only
when asked, so the Claude configs set `thinking_display: summarized` and the traces hold the reasoning summaries (display only: the
tokens and answers are unchanged; the thinking tokens themselves are billed inside `output_tokens`). Local models' reasoning text is
stored as well. Not stored: the raw HTTP exchange (only the content blocks, usage, request id and request parameters).

`rescore.py` writes `results.<tag>.jsonl`, `summary.<tag>.json` and a provenance file next to the originals, which it never
changes. Without `--benchmark` it reproduces the original results byte for byte (tested for every setup and checked on real
runs). A gold verdict, gold answer, gold rule id or changelog flag can be corrected this way. A question whose **text** changed
cannot: the model answered the old wording, so those questions are excluded and listed, and have to be run again.
Runs made before this was added (`trace_schema` < 2, i.e. the early Haiku rehearsals) cannot be rescored. `runs/` is not in
git: **back it up** (for example `tar czf runs-$(date +%F).tgz runs/` to somewhere outside the repo) after every experiment.

## Home group (Ollama on a consumer GPU)
`home_4b` and `home_9b` in `configs/grid.yaml` run Qwen3.5-4B and Qwen3.5-9B (Ollama tags `qwen3.5:4b`, `qwen3.5:9b`, thinking on,
32k context, the model card's thinking-mode sampling) on a machine that can run unattended, e.g. an 8 GB RTX 3060. Same family, so size is
the only difference; the vLLM/AWQ group (`local`) is untouched and stays for the 27B models. One request at a time
(`OLLAMA_NUM_PARALLEL=1`), concurrency 1; the orchestrator's specialists queue behind each other, so its wall-clock latency is not
comparable to the API cells (compare tokens). Passes, in order: `core` (closed_book, single, single_verifier), `multi` (orchestrator),
`control` (self-consistency).

Server settings (they must be set on the Ollama *server*, not in the shell that runs the experiments). For a systemd service,
`sudo systemctl edit ollama` and add under `[Service]`, then `sudo systemctl restart ollama`:
```
Environment="OLLAMA_FLASH_ATTENTION=1"
Environment="OLLAMA_KV_CACHE_TYPE=q8_0"
Environment="OLLAMA_NUM_PARALLEL=1"
Environment="OLLAMA_KEEP_ALIVE=-1"
```
Use the same settings for every home run (the KV-cache type is part of the setup; say so in the report). Then `ollama pull qwen3.5:4b`,
`ollama list` (digest) and `ollama show qwen3.5:<size>` (quantisation) go into the two model configs (`checkpoint_revision`, `quantization`).
`ollama ps` should show the model on the GPU (the 9B may stay partly on the CPU on 8 GB; that is the main speed limit).

Smoke test every setup on two dev questions first (no freeze needed; the first questions of the benchmark list are dev):
```bash
export SCRUTINEER_OLLAMA_URL=http://localhost:11434
for m in 4b 9b; do for s in closed_book single single_verifier single_orchestrator single_self_consistency; do
  CUDA_VISIBLE_DEVICES= python scripts/run_experiment.py configs/experiments/grid_ollama-qwen3.5-${m}-think_${s}.yaml --limit 2 --repeats 1
done; done
```
Check `python scripts/speed_summary.py runs/<run>` for each (output tokens per question, forced step limits, context errors). Then the grid
(`CUDA_VISIBLE_DEVICES=` keeps the embedding model off the GPU; run it in `tmux`; a re-run skips finished cells):
```bash
for gs in "home_4b core" "home_4b multi" "home_9b core" "home_9b multi" "home_4b control"; do set -- $gs
  systemd-inhibit --what=sleep env CUDA_VISIBLE_DEVICES= python scripts/run_grid.py --group $1 --stage $2
done
```
(4B: 2 repeats; 9B: 1 repeat; about 5 + 3 + 10 + 6 + 4 hours single-stream, in that order, so the most useful tables finish first.)

Hours: `python scripts/grid_plan.py --stage core` (decode speeds of both models are measured on the desktop; the output-token multiplier of the 4B is still a guess).

## Timing a model on a machine
`configs/experiments/speedtest_ollama_qwen3.5-9b_single.yaml` runs 6 dev-split questions (tiers 2-4) through `single` with Ollama's
`qwen3.5:9b` (Q4_K_M, 6.6 GB, fits an 8 GB card; the grid's AWQ build has 12.4 GB of weights and does not). It needs no freeze (dev only).
`python scripts/speed_summary.py runs/<run>` then prints tokens and calls per question and a least-squares fit of prompt-processing
and decode speed. It is a timing and token-count calibration only: other quantisation and server than the grid's, so its answers are not
study data. Set `CUDA_VISIBLE_DEVICES=` for the runner so that the embedding model stays on the CPU and leaves the VRAM to Ollama.

## Report
`python scripts/report.py runs/<run> ... [--latest]` writes to `report/` (gitignored: the failure export contains model
answers): `main_table.{md,tex}` (test split only; verdict accuracy and balanced accuracy (the mean of the per-verdict recalls, tiers 2-4), verdict accuracy without format errors, tier-1 exact match, rule-ID precision and
recall strict and lenient, format-error and invalid-submit rates, tokens per question, latency; mean ± std over repeats),
`tier_table.{md,tex}`, `verdict_recall.{md,tex}` (recall per gold verdict, the number of questions per verdict, balanced accuracy and over-abstention), `dev_vs_test.{md,tex}` (both splits side by side), `accuracy_vs_tokens.{png,pdf}` (one panel per model; colour marks the role, setups under study versus
compute-matched baselines, and marker shape plus a direct label mark the setup) and `failures.csv`: every wrong answer with
question, gold, answer, standalone versus trajectory recall, the verifier / orchestrator / self-consistency log where
relevant (both splits, with a `split` column), and an empty `failure_category` column to annotate by hand. Needs `pip install -e ".[report]"` (matplotlib).

## Design
- Rules are stored in SQLite (`data/rulebook.db`): one row per rule with hierarchy, cross-references and
  table/figure flags. Search is hybrid: FTS5 BM25 + dense `intfloat/e5-base-v2` embeddings, fused with
  reciprocal-rank fusion. Identical for every setup and model.
- **Abbreviation expansion (index side).** The rulebook uses abbreviations (TSAC, APPS, ...) that questions tend
  to spell out. For every rule, the glossary expansions of the abbreviations it uses are appended to its indexed
  text as one extra line (`Abbreviations: TSAC = Tractive System Accumulator Container`), for both BM25 and the
  dense embedding. Rule text shown to the model is never changed, queries are not rewritten, and the switch is
  `expand_abbreviations` in `configs/retrieval/default.yaml`. On the 20 seed questions this raised mean
  standalone recall@5/10/20 from 0.597/0.692/0.708 to 0.663/0.708/0.758 with no question getting worse.
- **Garbled tables and formulas.** A few rules extract badly (wrapped table headers, stacked formulas, diagram
  labels). `scripts/build_index.py` applies reviewed text overrides from `data/table_overrides.yaml` if it exists
  (only entries with `reviewed: true`). The file holds rule text, so it is gitignored and local; the applied rule ids
  and the file's hash are recorded in the index metadata and the retrieval fingerprint, so results are only
  comparable between runs that used the same file. Overrides exist for these rules (see `data/` for the text):
  - tables: D 7.6.6, EV 4.3.6, T 3.2.1, D 10.1.7;
  - formulas: D 9.1.1, D 9.2.2, D 9.3.2, D 9.3.3, D 9.4.1, D 9.4.2, S 2.4.6;
  - math italics folded to ASCII: A 1.2.8;
  - diagram labels: CV 4.1.1, EV 6.1.1.

  Only layout is changed: line breaks, pipe-table rows, one-line formulas, ASCII letters for math italics, and
  the values and words are those of the PDF. The one exception is the two diagram rules (CV 4.1.1, EV 6.1.1), where
  the flattened labels of a figure are replaced by a placeholder; those rules stay figure-dependent. The build
  prints any alphanumeric content that differs between a rule and its override. `scripts/recall_check.py` compares
  standalone retrieval recall before and after an index change.
- **`single_verifier`.** The `single` agent answers; a verifier gets the question, the whole submitted answer and the
  text of the cited rules plus the rules they cross-reference, and has `get_rule` and `follow_refs` but not
  `search_rules`. It returns accept or reject with a reason (`submit_review`). On reject the original agent gets the
  reason as the result of its `submit_answer` call and one chance to revise (the revision is not re-verified). If the
  verifier fails, the original answer stands and the failure is counted as `verifier_error_rate`. The first answer is
  kept and scored too, so the table shows initial against final accuracy, the intervention rate and, over tiers 2-4,
  how many interventions fixed a wrong verdict and how many broke a correct one (`net_fixes_per_verified_t2_4`).
  Tokens are reported per agent (agent, verifier, revision) and sum to the total.
- **`single_orchestrator`.** A router with no tools picks one or more rulebook parts (A, T, CV, EV, IN, S, D) with a
  short reason, seeing a map of the parts and their chapters. One specialist per part runs the `single` loop, but its
  `search_rules` only searches its part; `get_rule` and `follow_refs` cross parts. A merger with no tools gets the
  question, the routing, each specialist's answer and the text of the rules they cited (not their traces) and submits
  the final answer. A routing failure consults every part, a router choosing more than `max_parts` is truncated
  (both flagged), and a merger failure fails the question. The specialists of a question run concurrently
  (`parallel_specialists`, default true; note that the runner's own concurrency multiplies the number of simultaneous
  API calls). Latency is wall-clock time: `latency_s` is the question's wall time, the trace splits it into router,
  specialist phase and merger, and `specialists_sum_s` is what running them one after another would have taken
  (`llm_latency_s` stays the sum over LLM calls and exceeds wall time when they overlap). Logged per question: the
  routing, each specialist's answer, retrieved rules, time and tokens, the merge, and the overlap of the specialists'
  retrieved rules. A specialist's `submit_answer` has an explicit `relevant_rules_found` flag. With `false` (its part
  has nothing relevant, even after following cross-references) it gives no verdict, and the merger treats the report
  as "this part has nothing to add", not as a `not_specified` verdict; a verdict is required whenever the flag is
  true. If a submission is invalid the agent is told why and may submit once more (`invalid_submits` is logged). The
  share of specialists that found nothing (`specialist_no_relevant_rate`, and `no_relevant_for_all_rate` for
  questions where none found anything) is a routing-precision signal; it is probably low whenever specialists
  follow cross-references into other parts, so read it together with the retrieval overlap. Metrics: parts selected per question, retrieval overlap (the share of retrieved rules that more than
  one specialist retrieved, and the share of all retrievals that repeated another specialist's; defined for questions
  with two or more specialists), the parallel speed-up, and routing recall (the
  share of the gold rules' parts among those selected; undefined without gold rules). Routing recall is a
  diagnostic: a specialist can still reach a missed part through cross-references.
- **Compute-matched baseline.** `configs/experiments/seed_single_high_effort_*.yaml` is the plain `single` agent with the
  model's `effort` raised from `medium` to `high` through an experiment `overrides:` entry (no code, prices stay in one
  place). Compare it with `single_verifier` and `single_orchestrator` on tokens per question, which `analyze.py`
  reports (input and output, thinking included); effort does not match compute exactly, so match on measured tokens.
- **Answer channel.** Every setup ends with `submit_answer(verdict, answer, short_answer, cited_rule_ids)`;
  `short_answer` is the bare value with its unit for lookup questions and is what tier-1 exact match scores.
- **Self-consistency.** `single_self_consistency` runs the `single` agent k times (default 3, concurrently) and votes: first
  on the verdict, then, if `not_applicable` wins, on the normalised `short_answer` (the vote never sees the tier). Failed
  samples do not vote; a tie goes to the earliest tied sample and is logged. Citations and retrieved rules come from the
  chosen sample, tokens are summed over all samples. Metrics: `sc_agreement` (share of voting samples on the winning
  answer), `sc_verdict_agreement`, `sc_unanimous_rate`, `sc_tie_rate`, `sc_failed_sample_rate`.
- **Own-part citation share.** For each specialist, the share of its cited rules that lie in its own part
  (`specialist_own_part_share`, pooled over specialists; undefined for a specialist that found nothing or cited nothing):
  a needless-routing signal that also catches a specialist that found something, but elsewhere.
- **Invalid submissions.** A submission that fails validation is explained to the model once (`invalid_submits`, summed over
  every agent of a setup; `invalid_submit_rate` per setup). A step-limit stop keeps the tool list unchanged and tells the
  model to submit: Anthropic rejects replayed thinking blocks when the tool list changes.
- A run is fully described by one experiment config; full traces go to `runs/` (gitignored).
- Metrics: verdict accuracy, rule-ID precision/recall (strict/lenient), retrieval recall@k, tier-1 exact match
  (normalised `short_answer`; contains-match is secondary),
  tokens, cost, latency.

See `benchmark/README.md` for the question schema and labelling guidelines, and `CLAUDE.md` for conventions.
