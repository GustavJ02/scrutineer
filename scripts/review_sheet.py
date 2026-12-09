#!/usr/bin/env python3
"""Render a benchmark file as a review sheet (question, gold label, full text of every gold rule) for checking
labels by hand. Output goes to data/ (gitignored) because it quotes rule text.

    python scripts/review_sheet.py benchmark/questions/seed.jsonl           # with the draft labels
    python scripts/review_sheet.py benchmark/questions/seed.jsonl --blind   # without them, plus empty fields
"""

from __future__ import annotations

import argparse
import re
import sqlite3
from pathlib import Path

from scrutineer.eval.benchmark import load_questions
from scrutineer.eval.labels import SCENARIO_CHECK, make_search_hits, render_blind_sheet
from scrutineer.verdicts import prompt_block
from scrutineer.rulebook.store import changed_versions

ROOT = Path(__file__).resolve().parents[1]

# Part A sections/rules about how the rules themselves are interpreted and applied. They bear on what
# the verdicts mean (e.g. whether violating the intent of a rule counts as a violation: A 3.5.1).
INTERPRETATION_SECTIONS = ["A 3.1", "A 3.5", "A 3.6"]
INTERPRETATION_RULES = ["A 3.7.1"]  # protests may concern a rule interpretation
INTERPRETATION_WORDS = ("interpret", "intent", "clarif", "ambigu", "spirit", "not covered", "rules question")


def interpretation_section(con: sqlite3.Connection) -> list[str]:
    out = ["# Part A: rules about interpreting the rules", "",
           "Read these when applying the verdict definitions (`not_allowed` includes a rule's intent, A 3.5.1; `not_specified` is only for a case that the rules themselves defer to the Event Handbook or another document outside the rulebook, A 3.1.3-3.1.4; ambiguity, conflict and intent are decided as allowed or not_allowed). Selected sections: "
           + ", ".join(f"{i} ({con.execute('SELECT title FROM nodes WHERE id=?', (i,)).fetchone()[0]})"
                       for i in INTERPRETATION_SECTIONS) + f"; plus {', '.join(INTERPRETATION_RULES)}.", ""]
    ids: list[str] = []
    for sec in INTERPRETATION_SECTIONS:
        ids += [r[0] for r in con.execute("SELECT id FROM nodes WHERE parent_id=? AND kind='rule' ORDER BY ord", (sec,))]
    ids += INTERPRETATION_RULES
    for rid in ids:
        page, text = con.execute("SELECT page, text FROM nodes WHERE id=?", (rid,)).fetchone()
        out += [f"> **{rid}** (PDF p.{page})", ">", *[f"> {ln}" for ln in re.sub(r"\n{2,}", "\n", text).splitlines()], ""]
    others = [r[0] for r in con.execute("SELECT id, text FROM nodes WHERE part='A' AND kind='rule' ORDER BY ord")
              if r[0] not in ids and any(w in r[1].lower() for w in INTERPRETATION_WORDS)]
    out += ["Other part A rules whose text mentions " + ", ".join(f"'{w}'" for w in INTERPRETATION_WORDS)
            + " (ids only, not selected above): " + (", ".join(others) or "none"), "", "---", ""]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("file", type=Path)
    ap.add_argument("--db", type=Path, default=ROOT / "data" / "rulebook.db")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--only", help="comma-separated question ids: include only these")
    ap.add_argument("--exclude", help="comma-separated question ids to leave out")
    ap.add_argument("--blind", action="store_true",
                    help="hide draft verdict/answer/gold ids; add empty fields for your own labels")
    ap.add_argument("--extra-hits", type=int, default=4,
                    help="with --blind: extra top search-hit rules per question mixed into the shown rules, so the "
                    "draft gold set cannot be read off the sheet (0 = only gold rules and their cross-references)")
    a = ap.parse_args()
    con = sqlite3.connect(a.db)
    questions = load_questions([a.file])
    if a.only:
        questions = [q for q in questions if q.id in a.only.split(",")]
    if a.exclude:
        questions = [q for q in questions if q.id not in a.exclude.split(",")]
    if a.blind:
        dest = a.out or ROOT / "data" / f"review_{a.file.stem}_blind.md"
        hits = None
        if a.extra_hits > 0:
            import yaml

            from scrutineer.retrieval.embeddings import E5Embedder
            from scrutineer.retrieval.index import RuleIndex
            from scrutineer.retrieval.settings import RetrievalSettings

            settings = RetrievalSettings(**yaml.safe_load((ROOT / "configs" / "retrieval" / "default.yaml").read_text()))
            hits = make_search_hits(RuleIndex(a.db, E5Embedder(settings), settings), a.extra_hits)

        dest.write_text(render_blind_sheet(questions, con, hits))
        print(f"wrote {dest}")
        return
    out = [f"# Review sheet: {a.file.name}", "",
           "Check each gold verdict, answer and rule list against the PDF. Tick when verified; only you set "
           "`status: verified` in the JSONL.", ""]
    out += ["## Verdict definitions (shared with the prompts)", "", prompt_block(), ""]
    out += interpretation_section(con)
    for q in questions:
        out += [f"## {q.id} (tier {q.tier}, {q.source}, {q.status}) - [ ] verified", "",
                f"**Question:** {q.question}", ""]
        if q.scenario:
            out += [f"**Scenario:** {q.scenario}", ""]
        if q.tier >= 2:
            out += [f"- [ ] **Scenario check:** {SCENARIO_CHECK} If one is missing, name it here: ______ (the question must be "
                    "fixed or dropped).", ""]
        out += [f"**Gold verdict:** `{q.gold_verdict}`  ", f"**Gold answer:** {q.gold_answer}  ",
                *([f"**Accepted answers:** {'; '.join(q.accepted_answers)}  "] if q.accepted_answers else []),
                f"**Gold rules:** {', '.join(q.gold_rule_ids) or '(none: the rules are silent and no rule must be checked)'}  ",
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
