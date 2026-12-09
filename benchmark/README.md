# Benchmark

Questions about the **Formula Student Rules 2027 v1.1** (`rulebook_version = "FS-2027-v1.1"`). One JSON object
per line in `questions/*.jsonl`; `schema.json` is generated from `src/scrutineer/eval/benchmark.py`
(`python -m scrutineer.eval.benchmark --write-schema`). The rulebook text itself is never stored here: reference
rules by id and paraphrase gold answers.

## Schema
| field | meaning |
|---|---|
| `id` | unique, e.g. `t2-0007` |
| `tier` | 1 lookup, 2 yes/no permission, 3 multi-rule reasoning, 4 design scenario |
| `question`, `scenario` | the question; optional scenario text shown to the model |
| `gold_verdict` | `allowed` \| `not_allowed` \| `not_specified`; `null` for tier 1 |
| `gold_answer` | tier 1: a short checkable value (e.g. `2.0 mm`); tiers 2-4: a one or two sentence paraphrase |
| `accepted_answers` | optional, tier 1 only: other correct short answers (e.g. `["0.5 in"]` for `12.7 mm`); exact match passes for the gold answer or any of them |
| `gold_rule_ids` | the rules needed to justify the verdict, e.g. `["T 11.8.3"]`; may be empty only for `not_specified` |
| `rulebook_version` | `FS-2027-v1.1` |
| `changed_direct` | derived: a gold rule itself is in the rulebook changelog |
| `changed_via_ancestor` | derived: an ancestor section or chapter of a gold rule is in the changelog |
| `source` | `claude_draft` or `author` |
| `labels` | independent annotations `[{by, verdict, short_answer, rule_ids, missing_fact}]`; `verdict` is null for tier 1, the others are null when not given, an empty `rule_ids` means no rule needs checking, and `missing_fact` is `"none"` or the fact the scenario lacks |
| `status` | `draft` or `verified`. Only the human author sets `verified`. |
| `split` | optional, `dev` or `test`. Normally absent: the loader derives it from the file (every question in `seed.jsonl` is `dev`, the development set the system was tuned on; everything else is `test`, the evaluation set). Reports show test results as the main table and dev vs test as a comparison. |

The cross-field rules (tier 1 iff `gold_verdict` is null; `gold_rule_ids` empty only for `not_specified`) are
enforced by the loader, not expressed in `schema.json`.

`changed_direct` and `changed_via_ancestor` are filled by `python -m scrutineer.eval.benchmark --sync` from the
changelog; do not edit them by hand. The memorization analysis uses `changed_direct`.

## Files
- `questions/seed.jsonl`: 20 seed questions (5 per tier-1 lookup, and 5 each of `allowed`, `not_allowed`,
  `not_specified` over tiers 2-4), all `claude_draft` / `draft`. `python scripts/review_sheet.py
  benchmark/questions/seed.jsonl` writes `data/review_seed.md` with every gold rule's full text next to the label
  for checking (it is under `data/` because it quotes rules).
- **Blind review and independent labels.** `python scripts/review_sheet.py benchmark/questions/seed.jsonl --blind`
  writes `data/review_seed_blind.md`: question, scenario and rule text, but no draft verdict, answer or gold ids, with
  empty `verdict` / `short_answer` / `rule_ids` fields per question. The shown rules are the draft gold rules, the
  rules they cross-reference and a few search hits (`--extra-hits`, default 4), merged in rulebook order; with
  `--extra-hits 0` the shown set equals the draft gold set for most questions, which defeats blinding. After filling it in,
  `python scripts/import_labels.py data/review_seed_blind.md` stores your answers as a separate `labels` entry
  (`by: "gustav"`, replaced on re-import) and prints agreement with the `claude_draft` labels: verdict agreement and
  Cohen's kappa with a confusion matrix, tier-1 short-answer exact match, and rule-id set agreement. It never
  changes gold fields, `source` or `status`; `--dry-run` reports without writing.
- `python -m scrutineer.eval.benchmark --check FILE` validates ids, figure-dependence and derived flags.

## Independent labeler (triage)
A blind second labeler (`.claude/agents/rule-labeler.md`, model `fable`) labels questions from the rulebook alone and
flags what it is unsure of. It is a triage step: it never edits gold fields and never sets `status`; you decide every
label.

```bash
python scripts/prepare_labeler.py   # reserves a random sample (stratified by tier) for YOUR blind labelling and builds data/labeler/
python scripts/run_labeler.py --api-key  # one headless `claude -p --agent rule-labeler` per remaining question -> data/labels_fable.jsonl
python scripts/import_fable_labels.py   # stores a separate labels entry `by: "fable"` (categories only)
python scripts/labeling_triage.py   # data/labeling_triage.md: classes A-D with the agent's evidence quotes
python scripts/agreement.py         # pairwise agreement: claude_draft, gustav, fable
```
- **Blindness.** The agent gets one sheet per question (question, scenario, rule text; no draft verdict, answer or gold
  ids) and the rulebook text, all under `data/labeler/`. Subagent frontmatter cannot restrict paths or commands, so a
  `PreToolUse` hook declared in the agent's frontmatter (`.claude/hooks/labeler_guard.py`) enforces an allow-list: read
  only inside `data/labeler/`, and Bash only for `scripts/rule_cli.py get|follow|search`, one exact `pdftotext` form and
  a restricted `grep` on files in `data/labeler/`; everything else is blocked (fail closed). The agent's instructions
  repeat the rule. The guard works when the agent is launched with `--agent` (as `run_labeler.py` does), which was
  checked with a canary on decoy files; an already-running Claude Code session may not see a newly created agent.
- **Builds without Grep/Glob.** Some Claude Code builds have no `Grep`/`Glob` tools, so the restricted `grep` and
  `rule_cli.py search` are how the agent searches. The agent has no Write tool: it returns one JSON line per question
  and `run_labeler.py` validates and saves them.
- **Evidence.** Every quote is checked mechanically against the cited rule's text; quotes that are not found, and cited
  ids that do not exist, are listed in the triage. Quotes and flag details contain rulebook text, so they stay in
  `data/`; the benchmark file only stores the verdict, short answer, rule ids, confidence, flag types and recommendation.
- **Triage classes** (first match wins: D, C, B, A): D the agent recommends fixing or dropping the question; C it
  disagrees with the draft; B it agrees but is not highly confident, flags a problem, cites different rule ids or has
  unverifiable quotes; A everything else.
- **Cost and access.** `model: fable` needs usage credits on a claude.ai account; without them every call fails with an
  explicit message and nothing is written. `run_labeler.py --api-key` instead bills the `ANTHROPIC_API_KEY` from `.env`
  (the key is never printed, and the agent's sandbox cannot read `.env` or the environment), and `--max-budget-usd`
  caps the spend per question (default $3). A first run on ten questions cost about $1.50 in total. `--model` only
  exists to test the plumbing with a cheap model and refuses to write into `labels_fable.jsonl`.

## Growing the benchmark (batches)
New questions go into their own file (`questions/batch1.jsonl`, ids `b1-t<tier>-<nn>`), never into `seed.jsonl`, so
labels and verification of the seed are not disturbed. Several files can be listed in an experiment's `benchmark:`.

```bash
python scripts/sample_rules.py                     # 80 seeded slots + rule packets (data/drafting/) + your reserved ids (ids only)
# draft one question per slot following benchmark/DRAFTING_BRIEF.md (subagents or by hand) -> data/drafting/out_*.jsonl
python scripts/check_drafts.py data/drafting/out_1.jsonl        # mechanical gates; fix every error
python scripts/assemble_batch.py data/drafting/out_*.jsonl      # -> benchmark/questions/batch1.jsonl (refuses on errors)
python scripts/prepare_labeler.py --questions benchmark/questions/batch1.jsonl \
    --reserved-file data/labeler_reserved_b1.txt               # blind sheets for the Fable labeler (reserved ids excluded)
python scripts/run_labeler.py --api-key --questions benchmark/questions/batch1.jsonl \
    --reserved-file data/labeler_reserved_b1.txt --out data/labels_fable_b1.jsonl
python scripts/import_fable_labels.py data/labels_fable_b1.jsonl --questions benchmark/questions/batch1.jsonl
python scripts/labeling_triage.py --questions benchmark/questions/batch1.jsonl --labels data/labels_fable_b1.jsonl \
    --reserved data/labeler_reserved_b1.txt --out data/labeling_triage_b1.md
```
- **Slots are drawn first** with a seeded RNG: tier counts (12/20/28/20), 30% on rules changed in the changelog, 42% of
  the tier 3-4 questions spanning two rulebook parts (so routing and the orchestrator are tested on cross-part
  reasoning), every part covered, and up to 8 hunts for a genuine `not_specified`. The author's blind-labelling sample
  (20%, stratified by tier) is drawn from the slot ids before any question exists.
- **Gates** (`src/scrutineer/eval/quality.py`): no rule id in the text, no eight-word run copied from a gold rule,
  tier-4 scenarios present, tier-1 answers are values, every claimed scenario fact appears in the scenario,
  `not_specified` names its ambiguity, slot constraints met, no near-duplicates (also against `seed.jsonl`). A failure
  means redrafting.
- **`not_specified` means a named deferral.** Under the definitions, "no rule mentions it" is `allowed`; a `not_specified` needs a
  rule that itself leaves the deciding value, form or procedure to the Event Handbook (or another document outside the rulebook).
- **Two kinds of `not_specified`.** Genuine *ambiguity* turned out to be too rare and too subjective to build a class on (batch 1:
  2 candidates in 8 hunts; batch 2: 2 in 16; the author resolved all of them to a definite verdict), so the evaluation set has none.
  What it has instead is **deferral questions** (`questions/batch3.jsonl`, ids `b3-t2-<nn>`): the rulebook itself says that a value,
  deadline, form or procedure is defined in the Event Handbook (rules such as A 5.6.1, S 2.3.3, T 14.2.2, D 10.2.1), and the question
  asks about a case that only that value decides. The gold verdict is `not_specified`, the gold rule is the deferral rule, and it is
  checkable by reading one rule. They test whether a setup says "the rules do not give this" or invents an answer.
  Reports show `not_specified_recall` (how often a setup says so on these) and `abstention_rate_on_definite` (how often it says so
  when the rules do decide the question).
- Drafts stay `claude_draft` / `draft`; only you verify. The Fable labels and your own labels are the independent check.

## Scope
The corpus is **the rules PDF only** (FS Rules 2027 v1.1). The FAQs, the Event Handbook and official announcements
are excluded, although A 3.1.3-3.1.4 make them part of the rules. So `not_specified` means "the rules text of the PDF does not settle it"; the true competition answer may be in an
excluded document, and models cannot see it.

## Labelling guidelines
1. **Verdicts** (the same definitions are given to the models; `src/scrutineer/verdicts.py` is the single source):
   - `allowed`: the rules explicitly permit it, or no rule forbids it and every applicable rule is satisfied.
   - `not_allowed`: a rule forbids it, or an applicable rule (or its intent, A 3.5.1) is violated.
   - `not_specified`: the rules themselves leave the deciding value, deadline, form or procedure to the Event Handbook or
     another document outside the rulebook (A 3.1.3-3.1.4) and do not state it, so the rules text cannot settle the case;
     ambiguous wording, conflicting rules and questions of intent are not this case: decide them with the reading the rules best
     support, as `allowed` or `not_allowed`.
   - `not_applicable` (tier 1, `gold_verdict` null): the question asks for a value or fact.
2. **Tier 1** answers must be checkable automatically: a value with its unit, a single term, or a rule id.
   Write `gold_answer` the way a normalized comparison can match it (`25 mm`, not "about an inch"). Models give a
   bare `short_answer`; exact match compares it with `gold_answer` after normalising units, spacing, decimals and
   thousands separators (`2.0 millimetres` = `2 mm`, `11 320` = `11320`).
3. **`not_specified` is only for a named deferral.** Read every applicable rule first, searching the whole PDF. If they
   settle the question, the verdict is `allowed` (no rule forbids it and every applicable rule is satisfied, even if no
   sentence says "is allowed" and even if no rule mentions the thing at all) or `not_allowed` (an applicable rule or its intent
   is violated). If the wording is ambiguous, rules conflict or intent decides, choose the reading the rules best support and
   label it `allowed` or `not_allowed` (the author did this for every ambiguity batches 1-2 turned up). Use `not_specified`
   only when a rule itself says that the deciding value, deadline, form or procedure is defined in the Event Handbook or
   elsewhere outside the rulebook and the rules do not state it (confirm by searching the PDF). Do not use it as a hedge, and
   not for a scenario that merely lacks a fact (fix the scenario, see below).
4. **Gold rules** (`gold_rule_ids`) are the leaf rules needed to justify the verdict: every rule a correct answer
   needs, and no others. Cite the specific rule, not its section; a model citing the parent one level up is accepted
   by the lenient metric only. At least one is required for `allowed`, `not_allowed` and tier-1 lookups. For
   `not_specified`, list the rule that defers the matter to the Event Handbook (and any rule a reader must check to see that
   nothing else states it); if no particular rule is involved, leave the list empty.
   For a question with empty gold, recall and precision are undefined and excluded from averages; hallucinated-ID
   and citation rates still count.
5. **Complete scenarios.** A tier-4 scenario must state every fact that the applicable rules depend on (dimensions,
   materials, fluids, vehicle class, ...). Check each question against the rules it falls under: if the verdict would
   change with a fact the scenario does not give, fix the scenario or drop the question; a missing fact is not a reason
   for `not_specified`. The review sheets ask, for every question of tiers 2-4: "Is any fact needed for the verdict
   missing from the scenario?" (the importer stores the answer as `missing_fact` and the agreement report lists every
   question flagged).
6. **Avoid questions whose answer depends on a figure.** Figures are not available as text, so the answer could
   not be derived from the extracted rulebook. The rules below contain a figure caption or refer to a figure;
   do not use them as the sole basis of a question.
   - Caption inside the rule: T 1.1.11, T 1.1.18, T 2.1.3, T 2.1.4, T 3.10.6, T 3.12.6, T 3.15.5, T 3.16.4,
     T 4.2.3, T 4.3.1, T 4.3.4, T 5.5.5, T 8.2.4, T 14.8.3, CV 1.7.4, CV 2.6.1, CV 4.1.1, EV 6.1.1, D 4.1.6
   - Refers to a figure: T 1.1.16, T 3.12.2, T 3.15.1, T 3.15.4, T 4.1.1, T 4.2.1, T 5.4.6, T 14.1.2, CV 1.7.1,
     CV 1.8.2, EV 6.1.2
7. **Be careful with table rules.** Table text is extracted from the PDF layout and may be misaligned. Check the
   gold answer against the PDF itself, and prefer a table rule only when you have verified the cell you rely on.
   - Numbered table captions: A 1.2.8, T 3.2.1, EV 4.3.6, S 2.4.1, S 4.5.3, D 1.3.1, D 7.6.6, D 9.1.1
   - Table-like layout without a caption: T 2.1.4, T 4.3.4, T 4.6.2, T 11.9.2, CV 4.1.1, EV 6.1.1, IN 4.1.1,
     S 3.7.2, D 3.2.1, D 10.1.7
8. **Applicability.** Rules in `[EV ONLY]`, `[CV ONLY]` or `[DC ONLY]` chapters apply only to those vehicle
   classes; state the class in the question or scenario when it matters.
9. **No leakage.** Do not copy rule wording into the question; paraphrase so retrieval has to work.
10. **Provenance.** Questions drafted by Claude carry `source: "claude_draft"` and stay `draft` until the author
   has checked every label against the PDF. Evaluating Claude on questions Claude drafted is circular; the
   author's own questions (`source: "author"`) and independent `labels` are what break that circle.
