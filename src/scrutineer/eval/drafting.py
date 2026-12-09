"""Slots and rule packets for drafting new benchmark questions.

A *slot* fixes what one new question must look like before anyone drafts it: its id and tier, whether its gold rules
must include a rule changed in the changelog, whether its gold rules must span two rulebook parts, and whether it is
a hunt for a genuine ``not_specified`` (batch 2 hunted for real ambiguities; none held up, so hunts are retired; the drafter writes a normal
question when none is found). Slots are drawn with a seeded RNG from the eligible rules, so they do not depend on
anyone's taste; a *packet* is a slot plus the full text of its seed rule and of related rules.

Packets contain rulebook text, so they live under ``data/``.
"""

from __future__ import annotations

import json
import random
import re
import sqlite3
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any

PARTS = ("A", "T", "CV", "EV", "IN", "S", "D")
PART_QUOTA = {"A": 7, "T": 22, "CV": 7, "EV": 19, "IN": 7, "S": 8, "D": 10}  # sums to 80
# tier -> (count, changed slots, cross-part slots, not_specified hunts)
TIER_PLAN = {1: (12, 4, 0, 0), 2: (20, 6, 0, 2), 3: (28, 8, 12, 3), 4: (20, 6, 8, 3)}
# Batch 2: a few ordinary questions (tier -> (count, changed, cross-part, hunts)); the rest are chapter-sized hunts.
B2_ORDINARY_PLAN = {1: (2, 1, 0, 0), 2: (1, 0, 0, 0), 3: (2, 1, 1, 0), 4: (1, 0, 1, 0)}
_VALUE_RE = re.compile(r"\d+(?:[.,]\d+)?\s?(?:mm|cm|m|s|ms|min|h|kg|g|v|a|kw|kj|mj|n|kn|mpa|pa|bar|°|%|hz|ohm|ω|j|l|cm3|mm2)\b", re.I)
_MATH_RE = re.compile("[\U0001D400-\U0001D7FF]")
# Rules whose text is garbled until the table/formula overrides are applied (formulas, stacked fractions).
GARBLED = {"S 2.4.6", "D 9.1.1", "D 9.2.2", "D 9.3.2", "D 9.3.3", "D 9.4.1", "D 9.4.2", "D 10.1.7", "A 1.2.8"}


@dataclass
class RuleInfo:
    id: str
    part: str
    breadcrumb: str
    text: str
    changed: bool
    refs: list[str] = field(default_factory=list)  # resolved outgoing references to rules


@dataclass
class Slot:
    id: str
    tier: int
    changed: bool  # gold rules must include a rule that appears directly in the changelog
    cross_part: bool  # gold rules must come from at least two parts
    ns_hunt: bool  # look for a genuine not_specified; otherwise draft a normal question
    seed: str  # id of the seed rule the question is built around
    partner: str | None  # for cross-part slots: a referenced rule in another part
    packet: list[RuleInfo] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


def load_rules(con: sqlite3.Connection, exclude: set[str]) -> dict[str, RuleInfo]:
    """Eligible rules: no figure or table, no garbled formula, not already used as gold; with their references."""
    changed = {r[0] for r in con.execute("SELECT rule_id FROM changelog WHERE rule_id IS NOT NULL")}
    refs: dict[str, list[str]] = defaultdict(list)
    for src, dst in con.execute("SELECT e.src, e.dst FROM edges e JOIN nodes n ON n.id=e.dst WHERE e.resolved=1 AND n.kind='rule'"):
        refs[src].append(dst)
    out: dict[str, RuleInfo] = {}
    for rid, part, bc, text, fig, figref, tab in con.execute(
        "SELECT id, part, breadcrumb, text, figure_ids, figure_refs, has_table FROM nodes WHERE kind='rule' ORDER BY ord"
    ):
        if fig != "[]" or figref != "[]" or tab or rid in GARBLED or rid in exclude or _MATH_RE.search(text) or len(text) < 25:
            continue
        out[rid] = RuleInfo(rid, part, bc, text, rid in changed, refs.get(rid, []))
    return out


def _siblings(con: sqlite3.Connection, rid: str, pool: dict[str, RuleInfo], n: int, rng: random.Random) -> list[str]:
    parent = con.execute("SELECT parent_id FROM nodes WHERE id=?", (rid,)).fetchone()[0]
    sib = [r[0] for r in con.execute("SELECT id FROM nodes WHERE parent_id=? AND kind='rule' ORDER BY ord", (parent,)) if r[0] != rid and r[0] in pool]
    rng.shuffle(sib)
    return sib[:n]


def build_slots(con: sqlite3.Connection, exclude: set[str], seed: int = 1, prefix: str = "b1",
                plan: dict[int, tuple[int, int, int, int]] | None = None) -> list[Slot]:
    plan = plan or TIER_PLAN
    total = sum(v[0] for v in plan.values())
    rng = random.Random(seed)
    pool = load_rules(con, exclude)
    numeric = {i for i, r in pool.items() if _VALUE_RE.search(r.text)}
    # slot specs, most constrained first so that they get their pick of the pool
    specs: list[tuple[int, bool, bool, bool]] = []
    for tier, (n, n_changed, n_cross, n_ns) in plan.items():
        flags = [(True, False, False)] * n_changed + [(False, True, False)] * n_cross + [(False, False, True)] * n_ns
        flags += [(False, False, False)] * (n - len(flags))
        specs += [(tier, *f) for f in flags]
    specs.sort(key=lambda s: (-(s[1] + s[2]), s[0]))
    quota = {p: max(1, round(v * total / 80)) for p, v in PART_QUOTA.items()}  # unchanged for the 80-slot default
    taken: set[str] = set()
    slots: list[Slot] = []
    for tier, changed, cross, ns in specs:
        def ok(r: RuleInfo) -> bool:
            if r.id in taken or (changed and not r.changed) or (tier == 1 and r.id not in numeric):
                return False
            if cross:
                return any(pool[d].part != r.part for d in r.refs if d in pool)
            return True

        cand: dict[str, list[RuleInfo]] = defaultdict(list)
        for r in pool.values():
            if ok(r):
                cand[r.part].append(r)
        parts = [p for p in PARTS if cand[p] and quota[p] > 0] or [p for p in PARTS if cand[p]]
        part = rng.choices(parts, weights=[max(quota[p], 1) for p in parts])[0]
        seed_rule = rng.choice(cand[part])
        taken.add(seed_rule.id)
        quota[part] -= 1
        partner = None
        if cross:
            partner = rng.choice([d for d in seed_rule.refs if d in pool and pool[d].part != seed_rule.part])
        slots.append(Slot("", tier, changed, cross, ns, seed_rule.id, partner))
    # ids in tier order, then packets (seed, partner, references, siblings)
    counter: dict[int, int] = defaultdict(int)
    slots.sort(key=lambda s: (s.tier, s.seed))
    for s in slots:
        counter[s.tier] += 1
        s.id = f"{prefix}-t{s.tier}-{counter[s.tier]:02d}"
        ids = [s.seed] + ([s.partner] if s.partner else [])
        extra = [d for d in pool[s.seed].refs if d in pool and d not in ids][:2] if s.tier >= 3 else []
        ids += extra + _siblings(con, s.seed, pool, 2 if s.tier >= 3 else 1, rng)
        if s.partner:
            ids += _siblings(con, s.partner, pool, 1, rng)
        s.packet = [pool[i] for i in dict.fromkeys(ids)]
    return slots


HUNT_PART_CHAPTERS = {"A": 1, "T": 4, "CV": 1, "EV": 4, "IN": 2, "S": 2, "D": 2}  # 16 chapters
HUNT_TIERS = (2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4)
MAX_HUNT_RULES = 40


def build_hunt_slots(con: sqlite3.Connection, exclude: set[str], seed: int, prefix: str, first_number: dict[int, int],
                     part_chapters: dict[str, int] | None = None, tiers: tuple[int, ...] = HUNT_TIERS) -> list[Slot]:
    """Hunts for a genuine ``not_specified``. A random rule and its siblings rarely contain an ambiguity, so a hunt slot's
    packet is a whole chapter (up to 40 eligible rules, in rulebook order) that the drafter reads for a real conflict,
    undefined term, unscoped rule or decision left to the officials. One chapter per slot, never reused. Ids continue the
    numbering of the ordinary slots (``first_number`` maps tier to the next free number)."""
    rng = random.Random(seed * 7919 + 1)
    pool = load_rules(con, exclude)
    chapters: dict[str, list[RuleInfo]] = defaultdict(list)
    for r in pool.values():
        chapters[r.id.split(".")[0]].append(r)
    wanted = part_chapters or HUNT_PART_CHAPTERS
    picked: list[tuple[str, list[RuleInfo]]] = []
    for part, n in wanted.items():
        big = sorted(c for c, rs in chapters.items() if c.split(" ")[0] == part and len(rs) >= 10)
        rng.shuffle(big)
        picked += [(c, chapters[c][:MAX_HUNT_RULES]) for c in big[:n]]
    tier_list = list(tiers)
    rng.shuffle(tier_list)
    slots: list[Slot] = []
    counter = dict(first_number)
    for (chapter, rules), tier in zip(picked, tier_list, strict=False):
        seed_rule = rng.choice(rules)
        slots.append(Slot(f"{prefix}-t{tier}-{counter.setdefault(tier, 1):02d}", tier, False, False, True, seed_rule.id, None, rules))
        counter[tier] += 1
    return slots


def draw_reserved(slots: list[Slot], fraction: float, seed: int) -> list[str]:
    """Random sample of slot ids, stratified by tier, for the author's own blind labelling (ids only)."""
    rng = random.Random(seed)
    by_tier: dict[int, list[str]] = defaultdict(list)
    for s in slots:
        by_tier[s.tier].append(s.id)
    return sorted(i for ids in by_tier.values() for i in rng.sample(sorted(ids), round(len(ids) * fraction)))


def summary(slots: list[Slot]) -> dict[str, Any]:
    parts: dict[str, int] = defaultdict(int)
    for s in slots:
        parts[s.seed.split(" ")[0]] += 1
    t34 = [s for s in slots if s.tier >= 3]
    return {"slots": len(slots), "per_tier": {t: sum(s.tier == t for s in slots) for t in (1, 2, 3, 4)},
            "seed_part": dict(parts), "changed": sum(s.changed for s in slots), "cross_part_of_tiers_3_4": f"{sum(s.cross_part for s in t34)}/{len(t34)}",
            "ns_hunts": sum(s.ns_hunt for s in slots)}
