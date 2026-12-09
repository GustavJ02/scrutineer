#!/usr/bin/env python3
"""Assemble drafted questions into a benchmark file once they pass the gates (see scripts/check_drafts.py).

    python scripts/assemble_batch.py data/drafting/out_*.jsonl --out benchmark/questions/batch1.jsonl [--allow-partial]

Refuses to write if any gate reports an error. Without --allow-partial every slot of the packets file must be filled.
Drafts get source `claude_draft`, status `draft`, no labels and the changelog flags derived from the rule DB. The
drafters' `_notes` (which may quote rules) go to data/drafting/notes_<name>.jsonl, never into the benchmark file.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

from scrutineer.eval.benchmark import load_questions
from scrutineer.eval.quality import balance_report, load_slots, read_drafts, run_gates

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("drafts", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, default=ROOT / "benchmark" / "questions" / "batch1.jsonl")
    ap.add_argument("--packets", type=Path, default=ROOT / "data" / "drafting" / "packets_b1.jsonl")
    ap.add_argument("--existing", type=Path, nargs="*", default=[ROOT / "benchmark" / "questions" / "seed.jsonl"])
    ap.add_argument("--allow-partial", action="store_true")
    a = ap.parse_args()
    db = ROOT / "data" / "rulebook.db"
    con = sqlite3.connect(db)
    qs, notes, problems = [], {}, []
    for f in a.drafts:
        q, n, p = read_drafts(f, con)
        qs += q
        notes.update(n)
        problems += [f"{f.name}: {x}" for x in p]
    slots = load_slots(a.packets)
    issues = run_gates(qs, notes, slots, db, load_questions([f for f in a.existing if f.exists()]), problems)
    missing = sorted(set(slots) - {q.id for q in qs})
    for msg, level in issues:
        print(f"{level.upper():5} {msg}")
    if missing and not a.allow_partial:
        issues.append((f"{len(missing)} slots have no draft: {' '.join(missing)}", "error"))
        print(f"ERROR {len(missing)} slots have no draft: {' '.join(missing)}")
    if any(level == "error" for _, level in issues):
        print("\nnot written: fix the errors above")
        return 1
    qs.sort(key=lambda q: q.id)
    a.out.write_text("".join(q.model_dump_json() + "\n" for q in qs))
    note_file = ROOT / "data" / "drafting" / f"notes_{a.out.stem}.jsonl"
    note_file.write_text("".join(json.dumps({"id": q.id, **notes.get(q.id, {})}, ensure_ascii=False) + "\n" for q in qs))
    print(f"\nwrote {len(qs)} questions to {a.out} and their notes to {note_file}" + (f" ({len(missing)} slots still open)" if missing else ""))
    print(balance_report(qs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
