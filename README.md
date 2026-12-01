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
- A run is fully described by one experiment config; full traces go to `runs/` (gitignored).
- Metrics: verdict accuracy, rule-ID precision/recall (strict/lenient), retrieval recall@k, tier-1 exact match,
  tokens, cost, latency.

See `benchmark/README.md` for the question schema and labelling guidelines, and `CLAUDE.md` for conventions.
