#!/usr/bin/env python3
"""Run the independent labeler (``.claude/agents/rule-labeler.md``, model: fable) on the questions in data/labeler/.

One headless ``claude -p --agent rule-labeler`` process per question, so no question can influence another. The
agent's sandbox (tool list, hook and permission mode) comes from its definition; nothing here widens it. Each
reply is validated with the same parser as the import (ids, verdicts, enums); valid lines are merged into
``data/labels_fable.jsonl``. Raw replies and costs are kept in ``data/labeler_runs/``.

    python scripts/prepare_labeler.py            # once: reserve your sample and build data/labeler/
    python scripts/run_labeler.py [--ids t2-01,t2-02] [--concurrency 3]

Billing: by default Claude Code uses your claude.ai account (the Fable model needs usage credits there). With
``--api-key`` the key in ``.env`` (ANTHROPIC_API_KEY, never printed) is put in the environment of the ``claude``
process, so the run is billed to that API key; ``--max-budget-usd`` caps the spend per question either way. The agent
cannot read ``.env`` or the environment: its sandbox only allows the lookup commands.

``--model`` exists only to test the plumbing with a cheap model; it requires an explicit ``--out`` so that such a run
can never be written into ``data/labels_fable.jsonl`` (the file name says whose labels they are).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from scrutineer.env import load_dotenv
from scrutineer.eval.benchmark import load_questions
from scrutineer.eval.fable import parse_fable_jsonl
from scrutineer.eval.labels import select_ids

ROOT = Path(__file__).resolve().parents[1]
PROMPT = ("Label question {qid}. Its sheet is data/labeler/q/{qid}.md. Follow your instructions and reply with exactly "
          "one JSON line for this question and nothing else.")


def extract_result(stdout: str) -> dict[str, Any]:
    """The JSON document ``claude -p --output-format json`` prints (the last JSON object on stdout)."""
    for line in reversed(stdout.strip().splitlines()):
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(d, dict):
            return d
    raise ValueError("no JSON document in the output")


def run_one(qid: str, model: str | None, max_turns: int, timeout: int, budget: float) -> dict[str, Any]:
    cmd = ["claude", "-p", "--agent", "rule-labeler", "--permission-mode", "dontAsk", "--max-turns", str(max_turns),
           "--max-budget-usd", str(budget), "--output-format", "json"] + (["--model", model] if model else [])
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, input=PROMPT.format(qid=qid), capture_output=True, text=True, timeout=timeout, cwd=ROOT)
        doc = extract_result(proc.stdout)
    except (subprocess.TimeoutExpired, ValueError) as e:
        return {"id": qid, "error": f"{type(e).__name__}: {e}", "seconds": time.time() - t0}
    return {"id": qid, "doc": doc, "seconds": time.time() - t0, "stderr": proc.stderr[-500:]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ids", help="comma-separated question ids (default: every sheet in data/labeler/q/)")
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--max-turns", type=int, default=80)
    ap.add_argument("--timeout", type=int, default=1500, help="seconds per question")
    ap.add_argument("--api-key", action="store_true", help="bill the ANTHROPIC_API_KEY from .env instead of the account")
    ap.add_argument("--max-budget-usd", type=float, default=3.0, help="spend cap per question")
    ap.add_argument("--model", help="override the agent's model (plumbing tests only; needs --out)")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--questions", type=Path, default=ROOT / "benchmark" / "questions" / "seed.jsonl")
    ap.add_argument("--reserved-file", type=Path, default=ROOT / "data" / "labeler_reserved.txt")
    a = ap.parse_args()
    if a.api_key:
        load_dotenv(ROOT / ".env")
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise SystemExit("--api-key: ANTHROPIC_API_KEY is not set in .env or the environment")
    print("billing:", "ANTHROPIC_API_KEY (from .env)" if a.api_key else "the claude.ai account", flush=True)
    seed_file = ROOT / "benchmark" / "questions" / "seed.jsonl"
    if a.questions.resolve() != seed_file.resolve() and not a.out:
        raise SystemExit("another question file needs an explicit --out (and --reserved-file) so that its labels never "
                         "mix with the seed labels in labels_fable.jsonl")
    out = a.out or ROOT / "data" / "labels_fable.jsonl"
    if a.model and not a.out:
        raise SystemExit("--model needs an explicit --out: labels from another model must not land in labels_fable.jsonl")
    questions = load_questions([a.questions])
    reserved = set(a.reserved_file.read_text().split()) if a.reserved_file.exists() else set()
    sheets = sorted(p.stem for p in (ROOT / "data" / "labeler" / "q").glob("*.md"))
    try:
        ids = select_ids(sheets, [q.id for q in questions], reserved, a.ids.split(",") if a.ids else None)
    except ValueError as e:
        raise SystemExit(str(e)) from e
    runs_dir = ROOT / "data" / "labeler_runs"
    runs_dir.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    results: dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=max(1, a.concurrency)) as pool:
        for r in pool.map(lambda i: run_one(i, a.model, a.max_turns, a.timeout, a.max_budget_usd), ids):
            results[r["id"]] = r
            (runs_dir / f"{stamp}_{r['id']}.json").write_text(json.dumps(r, indent=2))
    labels: dict[str, str] = {}
    total = 0.0
    for qid in ids:
        r = results[qid]
        doc = r.get("doc") or {}
        cost = float(doc.get("total_cost_usd") or 0)
        total += cost
        if "error" in r or doc.get("is_error"):
            print(f"{qid}: FAILED ({r.get('error') or str(doc.get('result'))[:160]})")
            continue
        parsed, problems = parse_fable_jsonl(str(doc.get("result", "")), questions)
        good = parsed.get(qid)
        print(f"{qid}: {'ok' if good else 'NO VALID LABEL'}  turns={doc.get('num_turns')} cost=${cost:.2f} "
              f"models={list((doc.get('modelUsage') or {}).keys())}" + "".join(f"\n   note: {p}" for p in problems))
        if good:
            labels[qid] = json.dumps(json.loads(next(ln for ln in str(doc["result"]).splitlines() if f'"{qid}"' in ln)), ensure_ascii=False)
    existing: dict[str, str] = {}
    if out.exists():
        for ln in out.read_text().splitlines():
            if ln.strip():
                existing[json.loads(ln)["id"]] = ln
    existing.update(labels)
    if labels:  # never create or touch the output file when nothing was labelled
        out.write_text("".join(existing[k] + "\n" for k in sorted(existing)))
    print(f"\n{len(labels)}/{len(ids)} labelled; total cost ${total:.2f}; "
          + (f"wrote {out} ({len(existing)} labels)" if labels else "nothing written"))


if __name__ == "__main__":
    main()
