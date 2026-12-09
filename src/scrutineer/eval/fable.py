"""Output of the independent labeler agent (``.claude/agents/rule-labeler.md``): parsing, validation and a check that
every quoted piece of evidence really appears in the cited rule.

One JSON object per line::

    {id, verdict, short_answer, rule_ids, evidence: [{rule_id, quote}], confidence, confidence_reason,
     flags: [{type, detail}], recommendation, proposed_fix}

The file holds rulebook quotes, so it lives under ``data/``; only categories (verdict, rule ids, confidence, flag
types, recommendation) are imported into the benchmark file.
"""

from __future__ import annotations

import json
import re
import sqlite3
import unicodedata
from dataclasses import dataclass, field

from ..rulebook.ids import normalize_rule_id
from .benchmark import Question
from .labels import VERDICT_VALUES, ParsedLabel

FLAG_TYPES = ("missing_fact", "two_readings", "vehicle_class", "figure_or_table", "other")
CONFIDENCE = ("high", "medium", "low")
RECOMMENDATIONS = ("keep", "fix", "drop")
_NO_VERDICT = {None, "", "null", "none", "not_applicable"}


@dataclass
class FableLabel:
    id: str
    verdict: str | None
    short_answer: str | None
    rule_ids: list[str]
    evidence: list[dict[str, str]]
    confidence: str
    confidence_reason: str
    flags: list[dict[str, str]]
    recommendation: str
    proposed_fix: str | None
    quote_problems: list[str] = field(default_factory=list)  # filled by verify_against_rulebook

    def to_parsed(self) -> ParsedLabel:
        return ParsedLabel(self.verdict, self.short_answer, list(self.rule_ids), None, self.confidence,
                           sorted({f["type"] for f in self.flags}), self.recommendation)


def _strip_fences(text: str) -> str:
    return "\n".join(ln for ln in text.splitlines() if not ln.strip().startswith("```"))


def parse_fable_jsonl(text: str, questions: list[Question]) -> tuple[dict[str, FableLabel], list[str]]:
    tiers = {q.id: q.tier for q in questions}
    labels: dict[str, FableLabel] = {}
    problems: list[str] = []
    for n, line in enumerate(_strip_fences(text).splitlines(), 1):
        if not line.strip():
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            problems.append(f"line {n}: not JSON, ignored: {line[:60]!r}")
            continue
        if not isinstance(d, dict) or d.get("id") not in tiers:
            problems.append(f"line {n}: unknown or missing id {d.get('id') if isinstance(d, dict) else None!r}")
            continue
        qid = d["id"]
        bad: list[str] = []
        raw_v = d.get("verdict")
        verdict: str | None = None
        if str(raw_v).lower() not in {str(x) for x in _NO_VERDICT}:
            verdict = str(raw_v).lower().replace(" ", "_")
            if verdict not in VERDICT_VALUES:
                bad.append(f"verdict {raw_v!r}")
        if tiers[qid] == 1:
            verdict = None  # lookups have no verdict
        rec, conf = d.get("recommendation"), d.get("confidence")
        if rec not in RECOMMENDATIONS:
            bad.append(f"recommendation {rec!r}")
        if conf not in CONFIDENCE:
            bad.append(f"confidence {conf!r}")
        if tiers[qid] >= 2 and verdict is None and rec == "keep":
            bad.append("no verdict but recommendation keep")
        ids = d.get("rule_ids", [])
        ev = d.get("evidence", [])
        flags = d.get("flags", [])
        if not isinstance(ids, list) or not isinstance(ev, list) or not isinstance(flags, list):
            bad.append("rule_ids, evidence and flags must be lists")
        else:
            if any(not isinstance(e, dict) or "rule_id" not in e or "quote" not in e for e in ev):
                bad.append("evidence items need rule_id and quote")
            if any(not isinstance(f, dict) or f.get("type") not in FLAG_TYPES for f in flags):
                bad.append(f"flag types must be one of {FLAG_TYPES}")
        if bad:
            problems.append(f"{qid}: invalid ({'; '.join(bad)}); not imported")
            continue
        if qid in labels:
            problems.append(f"{qid}: duplicate line, the last one wins")
        sa = d.get("short_answer")
        labels[qid] = FableLabel(
            id=qid, verdict=verdict, short_answer=str(sa).strip() if sa not in (None, "") else None,
            rule_ids=list(dict.fromkeys(normalize_rule_id(str(i)) for i in ids)),
            evidence=[{"rule_id": normalize_rule_id(str(e["rule_id"])), "quote": str(e["quote"])} for e in ev],
            confidence=str(conf), confidence_reason=str(d.get("confidence_reason", "")),
            flags=[{"type": f["type"], "detail": str(f.get("detail", ""))} for f in flags],
            recommendation=str(rec), proposed_fix=(str(d["proposed_fix"]) if d.get("proposed_fix") else None))
    return labels, problems


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).replace("­", "").lower()
    s = re.sub(r"[‘’“”`\"']", "'", s)
    return re.sub(r"\s+", " ", s).strip()


def quote_in_rule(quote: str, rule_text: str) -> bool:
    """Every ellipsis-separated fragment of ``quote`` occurs in the rule text (whitespace, case and quote style are
    ignored). An empty quote never matches."""
    parts = [p.strip(" .,;:") for p in re.split(r"\.\.\.|…", quote)]
    parts = [_norm(p) for p in parts if p.strip(" .,;:")]
    text = _norm(rule_text)
    return bool(parts) and all(p in text for p in parts)


def verify_against_rulebook(labels: dict[str, FableLabel], con: sqlite3.Connection) -> list[str]:
    """Check cited ids exist as rules and that quotes occur in them; the result is also stored in each label's
    ``quote_problems`` so the triage shows it next to the evidence."""
    problems: list[str] = []
    for lab in labels.values():
        lab.quote_problems = []

        def rule_text(rid: str) -> str | None:
            row = con.execute("SELECT kind, text FROM nodes WHERE id=?", (rid,)).fetchone()
            return row[1] if row and row[0] == "rule" else None

        for rid in lab.rule_ids:
            if rule_text(rid) is None:
                lab.quote_problems.append(f"cited id {rid} is not a rule in the rulebook")
        for e in lab.evidence:
            text = rule_text(e["rule_id"])
            if text is None:
                lab.quote_problems.append(f"evidence rule {e['rule_id']} is not a rule in the rulebook")
            elif not quote_in_rule(e["quote"], text):
                lab.quote_problems.append(f"quote not found in {e['rule_id']}: {e['quote'][:70]!r}")
            if e["rule_id"] not in lab.rule_ids:
                lab.quote_problems.append(f"evidence for {e['rule_id']}, which is not among the cited rule_ids")
        problems += [f"{lab.id}: {p}" for p in lab.quote_problems]
    return problems


def attach(questions: list[Question], labels: dict[str, FableLabel], by: str = "fable") -> None:
    """Put the imported categories on the questions in memory (the same entry add_labels writes to the file)."""
    from .benchmark import Label

    for q in questions:
        lab = labels.get(q.id)
        if lab is None:
            continue
        q.labels = [x for x in q.labels if x.by != by] + [
            Label(by=by, verdict=lab.verdict, short_answer=lab.short_answer, rule_ids=lab.rule_ids,  # type: ignore[arg-type]
                  confidence=lab.confidence, flags=sorted({f["type"] for f in lab.flags}),  # type: ignore[arg-type]
                  recommendation=lab.recommendation)]  # type: ignore[arg-type]


