"""Mechanical gates for drafted questions. A failure means redrafting, never arguing with the gate.

Errors: a rule id in the question or scenario (it would make exact-id retrieval trivial), eight or more consecutive
words copied from a gold rule (leakage; gold answers must paraphrase), a tier-4 question without a scenario, a tier-1
answer that is not a value, a not_specified without a named deferral, a completeness
claim whose scenario phrase is not in the scenario, tiers 2-4 without `_notes.risky_reading`, a slot constraint that is not met, a near-duplicate.
Warnings: a tier-3 question without facts claimed, gold rules that never appear in the question's own packet.

Each draft may carry ``_notes`` (kept in data/, never in the benchmark file):
  facts:     [{fact, rule_id, scenario_phrase}] one per fact an applicable rule depends on; the phrase must occur in
             the question or scenario text
  risky_reading: tiers 2-4: the most plausible other verdict and why it is wrong
  ambiguity: for not_specified, which rule defers which value, form or procedure to the Event Handbook (the field keeps its old name)
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..rulebook.ids import extract_rule_ids
from .benchmark import RULEBOOK_VERSION, Question, check, derive_flags
from .drafting import RuleInfo, Slot
from .normalize import normalize_answer

LEAK_WORDS = 8
STOP = set("the a an of to is are be in on at for and or with by that this it its as from must may not no any all".split())


@dataclass
class Issue:
    level: str  # error | warn
    qid: str
    code: str
    message: str


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def longest_common_run(a: list[str], b: list[str]) -> int:
    """Longest run of consecutive words occurring in both lists."""
    best = 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            if x == y:
                cur[j] = prev[j - 1] + 1
                best = max(best, cur[j])
        prev = cur
    return best


def check_question(q: Question, con: sqlite3.Connection, notes: dict[str, Any] | None, slot: Slot | None) -> list[Issue]:
    out: list[Issue] = []

    def err(code: str, msg: str) -> None:
        out.append(Issue("error", q.id, code, msg))

    def warn(code: str, msg: str) -> None:
        out.append(Issue("warn", q.id, code, msg))

    text = q.question + " " + (q.scenario or "")
    if ids := extract_rule_ids(text):
        err("rule_id_in_text", f"the question or scenario mentions rule ids {sorted(set(ids))}")
    tw = _words(text)
    gold_text = {g: (con.execute("SELECT text FROM nodes WHERE id=?", (g,)).fetchone() or [""])[0] for g in q.gold_rule_ids}
    for g, rt in gold_text.items():
        run = longest_common_run(tw, _words(rt))
        if run >= LEAK_WORDS:
            err("leak_question", f"{run} consecutive words of the question/scenario are copied from {g}")
        if q.tier >= 2:
            run = longest_common_run(_words(q.gold_answer), _words(rt))
            if run >= LEAK_WORDS:
                err("leak_answer", f"{run} consecutive words of the gold answer are copied from {g}")
    if q.tier == 4 and not q.scenario:
        err("no_scenario", "tier-4 questions need a scenario")
    if q.tier == 3 and not q.scenario:
        warn("no_scenario", "tier-3 question without a scenario: every fact must be in the question")
    if q.tier == 1:
        a = normalize_answer(q.gold_answer)
        if not re.search(r"\d", a) and len(a.split()) > 3:
            err("tier1_not_a_value", f"gold answer {q.gold_answer!r} is not a bare value")
        if len(q.gold_answer) > 40:
            err("tier1_not_a_value", "tier-1 gold answers must be short (a value with its unit)")
    notes = notes or {}
    if q.tier >= 2 and not str(notes.get("risky_reading", "")).strip():
        err("no_risky_reading", "tiers 2-4 need _notes.risky_reading: the most plausible other verdict and why it is wrong")
    if q.gold_verdict == "not_specified" and not str(notes.get("ambiguity", "")).strip():
        err("ns_without_reason", "not_specified needs _notes.ambiguity naming the rule that defers the deciding value, form or procedure to the Event Handbook")
    if q.tier >= 3:
        facts = notes.get("facts") or []
        if not facts:
            warn("no_facts_claimed", "no _notes.facts: completeness of the scenario is not documented")
        norm = " ".join(text.lower().split())
        for f in facts:
            ph = " ".join(str(f.get("scenario_phrase", "")).lower().split())
            if not ph or ph not in norm:
                err("fact_not_in_scenario", f"claimed fact {f.get('fact')!r}: phrase {f.get('scenario_phrase')!r} is not in the text")
    if slot is not None:
        if q.tier != slot.tier:
            err("slot_tier", f"slot is tier {slot.tier}, question tier {q.tier}")
        if slot.changed and not q.changed_direct:
            err("slot_changed", "slot requires a gold rule that appears directly in the changelog")
        if slot.cross_part and len({g.split(" ")[0] for g in q.gold_rule_ids}) < 2:
            err("slot_cross_part", "slot requires gold rules from at least two parts")
        if slot.seed not in q.gold_rule_ids and not (slot.changed and q.changed_direct):
            warn("slot_seed", f"seed rule {slot.seed} is not among the gold rules")
    return out


def near_duplicates(questions: list[Question], others: list[Question], threshold: float = 0.6) -> list[Issue]:
    """Pairs whose content words overlap strongly (Jaccard), or with identical gold sets and the same verdict."""
    out: list[Issue] = []

    def bag(q: Question) -> set[str]:
        return {w for w in _words(q.question + " " + (q.scenario or "")) if w not in STOP}

    pool = [(q, bag(q)) for q in questions] + [(q, bag(q)) for q in others]
    for i, (a, ba) in enumerate(pool[: len(questions)]):
        for b, bb in pool[i + 1 :]:
            j = len(ba & bb) / len(ba | bb) if (ba | bb) else 0.0
            if j >= threshold:
                out.append(Issue("error", a.id, "near_duplicate", f"{j:.2f} word overlap with {b.id}"))
            elif a.gold_rule_ids and set(a.gold_rule_ids) == set(b.gold_rule_ids) and a.gold_verdict == b.gold_verdict and a.tier == b.tier:
                out.append(Issue("warn", a.id, "same_gold", f"same tier, verdict and gold rules as {b.id}"))
    return out


def balance_report(questions: list[Question], targets: dict[int, int] | None = None) -> str:
    n = len(questions)
    tiers = Counter(q.tier for q in questions)
    verdicts = Counter(q.gold_verdict for q in questions if q.tier >= 2)
    parts = Counter(g.split(" ")[0] for q in questions for g in set(q.gold_rule_ids))
    t34 = [q for q in questions if q.tier >= 3]
    cross = sum(len({g.split(' ')[0] for g in q.gold_rule_ids}) >= 2 for q in t34)
    lines = [f"questions: {n}",
             "per tier: " + ", ".join(f"t{t}={tiers[t]}" + (f"/{targets[t]}" if targets else "") for t in (1, 2, 3, 4)),
             "verdicts (tiers 2-4): " + ", ".join(f"{k}={v}" for k, v in sorted(verdicts.items(), key=str)),
             f"changed_direct: {sum(q.changed_direct for q in questions)}/{n} ({sum(q.changed_direct for q in questions) / max(n, 1):.0%})",
             f"gold rules spanning >=2 parts, tiers 3-4: {cross}/{len(t34)}",
             "parts in gold rules: " + ", ".join(f"{p}={parts[p]}" for p in ("A", "T", "CV", "EV", "IN", "S", "D")),
             f"not_specified: {verdicts['not_specified']}/{sum(verdicts.values())}"]
    return "\n".join(lines)


DRAFT_FIELDS = ("id", "tier", "question", "scenario", "gold_verdict", "gold_answer", "accepted_answers", "gold_rule_ids")


def load_slots(path: Path) -> dict[str, Slot]:
    out: dict[str, Slot] = {}
    for line in path.read_text().splitlines():
        d = json.loads(line)
        d["packet"] = [RuleInfo(**r) for r in d["packet"]]
        out[d["id"]] = Slot(**d)
    return out


def read_drafts(path: Path, con: sqlite3.Connection) -> tuple[list[Question], dict[str, dict[str, Any]], list[str]]:
    """Draft lines -> questions (source claude_draft, status draft, changelog flags derived) and their ``_notes``."""
    qs: list[Question] = []
    notes: dict[str, dict[str, Any]] = {}
    problems: list[str] = []
    for n, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            d = json.loads(line)
            notes[d["id"]] = d.pop("_notes", {}) or {}
            q = Question(**{k: d[k] for k in DRAFT_FIELDS if k in d}, source="claude_draft", status="draft", labels=[],
                         rulebook_version=RULEBOOK_VERSION)
            q.changed_direct, q.changed_via_ancestor = derive_flags(con, q.gold_rule_ids)
            qs.append(q)
        except Exception as e:  # noqa: BLE001
            problems.append(f"line {n}: {type(e).__name__}: {str(e)[:160]}")
    return qs, notes, problems


def run_gates(qs: list[Question], notes: dict[str, dict[str, Any]], slots: dict[str, Slot], db: Path,
              others: list[Question], problems: list[str] | None = None) -> list[tuple[str, str]]:
    """All gates; returns (message, level) pairs."""
    con = sqlite3.connect(db)
    issues = [(p, "error") for p in problems or []]
    for q in qs:
        if q.id not in slots:
            issues.append((f"{q.id}: not a slot of this batch", "error"))
        issues += [(f"{i.qid}: [{i.code}] {i.message}", i.level) for i in check_question(q, con, notes.get(q.id), slots.get(q.id))]
    issues += [(p, "error") for p in check(qs, db) if p.startswith("ERROR") and "changed flags" not in p]
    issues += [(f"{i.qid}: [{i.code}] {i.message}", i.level) for i in near_duplicates(qs, others)]
    ids = [q.id for q in qs]
    issues += [(f"{i}: duplicate id in the drafts", "error") for i in sorted(set(ids)) if ids.count(i) > 1]
    return issues
