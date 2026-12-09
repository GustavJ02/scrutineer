"""Benchmark questions: schema, loading, validation against the rule DB, changelog-derived flags.

CLI: ``python -m scrutineer.eval.benchmark --write-schema | --check FILE | --sync FILE``
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, PrivateAttr, field_validator, model_serializer, model_validator

from ..rulebook.ids import normalize_rule_id
from ..rulebook.store import changed_versions

ROOT = Path(__file__).resolve().parents[3]
RULEBOOK_VERSION = "FS-2027-v1.1"


class Label(BaseModel):
    """An independent annotation of a question. ``verdict`` is null for tier-1 lookups; ``short_answer`` and
    ``rule_ids`` are null when the annotator did not give them (an empty ``rule_ids`` list means "no rule needs
    checking")."""

    model_config = ConfigDict(extra="forbid")
    by: str
    verdict: Literal["allowed", "not_allowed", "not_specified"] | None
    short_answer: str | None = None
    rule_ids: list[str] | None = None
    # Scenario completeness check (tiers 2-4): "none" if no fact needed for the verdict is missing from the
    # scenario, otherwise the missing fact; null when not answered. A scenario with a missing fact must be fixed
    # or dropped.
    missing_fact: str | None = None
    # Triage fields from the labeler agent. Only categories are stored here: its evidence quotes and flag details
    # quote the rulebook and stay in data/labels_fable.jsonl, never in this committed file.
    confidence: Literal["high", "medium", "low"] | None = None
    flags: list[str] | None = None  # flag types: missing_fact | two_readings | vehicle_class | figure_or_table | other
    recommendation: Literal["keep", "fix", "drop"] | None = None


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    tier: Literal[1, 2, 3, 4]  # 1 lookup, 2 yes/no permission, 3 multi-rule reasoning, 4 design scenario
    question: str
    scenario: str | None = None
    gold_verdict: Literal["allowed", "not_allowed", "not_specified"] | None  # null for tier 1
    gold_answer: str
    accepted_answers: list[str] = []  # tier 1 only: other correct short answers (exact match accepts any of them)
    gold_rule_ids: list[str] = []  # empty only when gold_verdict is not_specified (see validator)
    rulebook_version: str = RULEBOOK_VERSION
    changed_direct: bool = False  # derived: a gold rule itself appears in the changelog
    changed_via_ancestor: bool = False  # derived: an ancestor section/chapter of a gold rule does
    source: Literal["claude_draft", "author"]
    labels: list[Label] = []
    status: Literal["draft", "verified"] = "draft"
    # dev = used while building the system (prompts, definitions, retrieval were tuned looking at it); test = the evaluation
    # set. Normally absent in the file: the loader derives it from the file name (every question in seed.jsonl is dev,
    # everything else test) and ``effective_split`` returns it. It is never written back by the tools that rewrite
    # question files; an explicit value in a file wins.
    split: Literal["dev", "test"] | None = None
    _file_split: Literal["dev", "test"] | None = PrivateAttr(default=None)

    @model_serializer(mode="wrap")
    def _omit_unset_split(self, handler: Any) -> dict[str, Any]:
        out: dict[str, Any] = handler(self)
        if out.get("split") is None:  # rewriting a question file must not add `"split": null` to every line
            out.pop("split", None)
        return out

    @property
    def effective_split(self) -> Literal["dev", "test"]:
        return self.split or self._file_split or "test"

    @field_validator("gold_rule_ids")
    @classmethod
    def _normalise(cls, v: list[str]) -> list[str]:
        return [normalize_rule_id(i) for i in v]

    @model_validator(mode="after")
    def _check_consistency(self) -> Question:
        if (self.tier == 1) != (self.gold_verdict is None):
            raise ValueError("gold_verdict must be null exactly for tier 1")
        if self.accepted_answers and self.tier != 1:
            raise ValueError("accepted_answers is only for tier-1 lookups")
        if not self.gold_rule_ids and self.gold_verdict != "not_specified":
            raise ValueError("gold_rule_ids may be empty only when gold_verdict is not_specified")
        return self


DEV_FILES = {"seed.jsonl"}


def split_for_path(path: Path) -> Literal["dev", "test"]:
    return "dev" if path.name in DEV_FILES else "test"


def load_questions(paths: list[Path]) -> list[Question]:
    out: list[Question] = []
    for p in paths:
        for n, line in enumerate(p.read_text().splitlines(), 1):
            if line.strip():
                try:
                    q = Question.model_validate_json(line)
                except ValueError as e:
                    raise ValueError(f"{p}:{n}: {e}") from e
                q._file_split = split_for_path(p)
                out.append(q)
    ids = [q.id for q in out]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"duplicate question ids: {sorted(dupes)}")
    return out


def derive_flags(con: sqlite3.Connection, gold: list[str]) -> tuple[bool, bool]:
    direct = via = False
    for g in gold:
        v = changed_versions(con, g)
        direct |= bool(v["direct"])
        via |= bool(v["ancestor"])
    return direct, via


def check(questions: list[Question], db: Path) -> list[str]:
    """Problems (errors) and warnings found by comparing questions with the rule DB."""
    con = sqlite3.connect(db)
    problems: list[str] = []
    for q in questions:
        for g in q.gold_rule_ids:
            row = con.execute("SELECT kind, figure_ids, figure_refs, has_table FROM nodes WHERE id=?", (g,)).fetchone()
            if row is None or row[0] != "rule":
                problems.append(f"ERROR {q.id}: gold rule {g} is not a rule in the DB")
                continue
            if json.loads(row[1]) or json.loads(row[2]):
                problems.append(f"ERROR {q.id}: gold rule {g} is figure-dependent")
            if row[3]:
                problems.append(f"WARN  {q.id}: gold rule {g} contains a table (verify against the PDF)")
        d, v = derive_flags(con, q.gold_rule_ids)
        if (d, v) != (q.changed_direct, q.changed_via_ancestor):
            problems.append(f"ERROR {q.id}: changed flags are {(q.changed_direct, q.changed_via_ancestor)}, "
                            f"derived {(d, v)}; run --sync")
        if q.rulebook_version != RULEBOOK_VERSION:
            problems.append(f"ERROR {q.id}: rulebook_version {q.rulebook_version}")
    return problems


def sync(path: Path, db: Path) -> int:
    """Rewrite ``path`` with changelog-derived flags (the only fields this touches)."""
    con = sqlite3.connect(db)
    qs = load_questions([path])
    for q in qs:
        q.changed_direct, q.changed_via_ancestor = derive_flags(con, q.gold_rule_ids)
    path.write_text("".join(q.model_dump_json() + "\n" for q in qs))
    return len(qs)


def write_schema(path: Path) -> None:
    path.write_text(json.dumps(Question.model_json_schema(), indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write-schema", action="store_true")
    ap.add_argument("--check", type=Path)
    ap.add_argument("--sync", type=Path)
    ap.add_argument("--db", type=Path, default=ROOT / "data" / "rulebook.db")
    a = ap.parse_args()
    if a.write_schema:
        write_schema(ROOT / "benchmark" / "schema.json")
    if a.sync:
        print(f"synced {sync(a.sync, a.db)} questions")
    if a.check:
        qs = load_questions([a.check])
        problems = check(qs, a.db)
        print("\n".join(problems) or "ok")
        print(f"{len(qs)} questions, {sum(p.startswith('ERROR') for p in problems)} errors")
        raise SystemExit(any(p.startswith("ERROR") for p in problems))


if __name__ == "__main__":
    main()
