#!/usr/bin/env python3
"""Render a benchmark file as a review sheet (question, gold label, full text of every gold rule) for checking
labels by hand. Output goes to data/ (gitignored) because it quotes rule text.

    python scripts/review_sheet.py benchmark/questions/seed.jsonl
"""

from __future__ import annotations

import argparse
import re
import sqlite3
from pathlib import Path

from scrutineer.eval.benchmark import load_questions
from scrutineer.rulebook.store import changed_versions

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("file", type=Path)
    ap.add_argument("--db", type=Path, default=ROOT / "data" / "rulebook.db")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    con = sqlite3.connect(a.db)
    out = [f"# Review sheet: {a.file.name}", "",
           "Check each gold verdict, answer and rule list against the PDF. Tick when verified; only you set "
           "`status: verified` in the JSONL.", ""]
    for q in load_questions([a.file]):
        out += [f"## {q.id} (tier {q.tier}, {q.source}, {q.status}) - [ ] verified", "",
                f"**Question:** {q.question}", ""]
        if q.scenario:
            out += [f"**Scenario:** {q.scenario}", ""]
        out += [f"**Gold verdict:** `{q.gold_verdict}`  ", f"**Gold answer:** {q.gold_answer}  ",
                f"**Gold rules:** {', '.join(q.gold_rule_ids)}  ",
                f"**Changelog:** changed_direct={q.changed_direct}, changed_via_ancestor={q.changed_via_ancestor}", ""]
        for rid in q.gold_rule_ids:
            page, text = con.execute("SELECT page, text FROM nodes WHERE id=?", (rid,)).fetchone()
            v = changed_versions(con, rid)
            note = f" (changelog: direct {v['direct']}, ancestor {v['ancestor']})" if v["direct"] or v["ancestor"] else ""
            out += [f"> **{rid}** (PDF p.{page}){note}", ">", *[f"> {ln}" for ln in re.sub(r"\n{2,}", "\n", text).splitlines()], ""]
    dest = a.out or ROOT / "data" / f"review_{a.file.stem}.md"
    dest.write_text("\n".join(out))
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
