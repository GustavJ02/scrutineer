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

Status: phase 1 (rulebook index, `closed_book`, `single`, Anthropic, eval runner, 20 draft seed questions).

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
- **Answer channel.** Every setup ends with `submit_answer(verdict, answer, short_answer, cited_rule_ids)`;
  `short_answer` is the bare value with its unit for lookup questions and is what tier-1 exact match scores.
- A run is fully described by one experiment config; full traces go to `runs/` (gitignored).
- Metrics: verdict accuracy, rule-ID precision/recall (strict/lenient), retrieval recall@k, tier-1 exact match
  (normalised `short_answer`; contains-match is secondary),
  tokens, cost, latency.

See `benchmark/README.md` for the question schema and labelling guidelines, and `CLAUDE.md` for conventions.
