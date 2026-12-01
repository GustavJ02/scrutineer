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
| `orchestrator` | routes to specialist agents, one per rulebook part (T, EV, IN, ...) and combines answers |

Status: phase 1 (rulebook index, `closed_book`, `single`, `single_verifier`, `single_orchestrator`, Anthropic, eval runner, 20 draft seed questions). Local models are not built yet.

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
python scripts/run_experiment.py configs/experiments/<name>.yaml
python scripts/analyze.py runs/<run_id>
```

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
- A run is fully described by one experiment config; full traces go to `runs/` (gitignored).
- Metrics: verdict accuracy, rule-ID precision/recall (strict/lenient), retrieval recall@k, tier-1 exact match
  (normalised `short_answer`; contains-match is secondary),
  tokens, cost, latency.

See `benchmark/README.md` for the question schema and labelling guidelines, and `CLAUDE.md` for conventions.
