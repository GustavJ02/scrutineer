"""The labeling triage: every question the labeler agent labelled, sorted by how much checking it needs.

A  agrees with the draft, high confidence, no flags, same rule ids: quick check
B  agrees on the verdict or value, but medium/low confidence, flagged, or different rule ids: careful check
C  disagrees with the draft: careful check, both labels shown
D  the agent recommends fixing or dropping the question: the author decides

A question goes into the first matching class in the order D, C, B, A: a question that is both flagged unanswerable
and in disagreement is a D, because its label is not reliable either way.
"""

from __future__ import annotations

from .benchmark import Question
from .fable import FableLabel
from .normalize import exact_match

CATEGORY_TITLES = {
    "A": "A. Agrees, high confidence, no flags: quick check",
    "B": "B. Agrees, but medium/low confidence, flagged or different rule ids: careful check",
    "C": "C. Disagrees with the draft: careful check",
    "D": "D. The labeler recommends fixing or dropping the question: your decision",
}


def agrees(q: Question, f: FableLabel) -> bool:
    if q.tier == 1:
        return bool(f.short_answer) and exact_match(f.short_answer or "", q.gold_answer, q.accepted_answers)
    return f.verdict is not None and f.verdict == q.gold_verdict


def categorize(q: Question, f: FableLabel) -> tuple[str, list[str]]:
    reasons: list[str] = []
    if f.recommendation in ("fix", "drop"):
        return "D", [f"recommends {f.recommendation}"]
    if not agrees(q, f):
        return "C", ["different value" if q.tier == 1 else f"verdict {f.verdict} vs draft {q.gold_verdict}"]
    if f.confidence != "high":
        reasons.append(f"confidence {f.confidence}")
    if f.flags:
        reasons.append("flags: " + ", ".join(sorted({x["type"] for x in f.flags})))
    if set(f.rule_ids) != set(q.gold_rule_ids):
        reasons.append("rule ids differ")
    if [p for p in f.quote_problems if "not among the cited" not in p]:  # a quote from an uncited rule is only a note
        reasons.append("evidence quotes could not all be verified")
    return ("B", reasons) if reasons else ("A", [])


def _block(q: Question, f: FableLabel, cat: str, reasons: list[str]) -> list[str]:
    draft_ans = q.gold_answer
    out = [f"### {q.id} · tier {q.tier}" + (f" · {'; '.join(reasons)}" if reasons else ""), "",
           f"**Question:** {q.question}", ""]
    if q.scenario:
        out += [f"**Scenario:** {q.scenario}", ""]
    out += ["| | draft (claude_draft) | fable |", "|---|---|---|",
            f"| verdict | {q.gold_verdict or '(lookup)'} | {f.verdict or '(none)'} |",
            f"| answer | {draft_ans} | {f.short_answer or '(none)'} |",
            f"| rule ids | {', '.join(q.gold_rule_ids) or '(none)'} | {', '.join(f.rule_ids) or '(none)'} |", ""]
    only_d, only_f = sorted(set(q.gold_rule_ids) - set(f.rule_ids)), sorted(set(f.rule_ids) - set(q.gold_rule_ids))
    if only_d or only_f:
        out += [f"Rule ids only in the draft: {', '.join(only_d) or '-'}; only in fable: {', '.join(only_f) or '-'}", ""]
    out += [f"**Confidence:** {f.confidence}: {f.confidence_reason}", ""]
    if f.flags:
        out += ["**Flags:**"] + [f"- `{x['type']}`: {x['detail']}" for x in f.flags] + [""]
    out += [f"**Recommendation:** {f.recommendation}" + (f". Proposed fix: {f.proposed_fix}" if f.proposed_fix else ""), ""]
    out += ["**Evidence:**"] + [f"- {e['rule_id']}: \"{e['quote']}\"" for e in f.evidence] or ["(none)"]
    if f.quote_problems:
        out += ["", "**Notes from the automatic evidence check:**"] + [f"- {p}" for p in f.quote_problems]
    return out + ["", "---", ""]


def render_triage(questions: list[Question], labels: dict[str, FableLabel], reserved: list[str],
                  agreement_text: str, problems: list[str]) -> str:
    by_id = {q.id: q for q in questions}
    classified: dict[str, list[tuple[Question, FableLabel, list[str]]]] = {c: [] for c in CATEGORY_TITLES}
    for qid in sorted(labels):
        if qid in by_id:
            cat, reasons = categorize(by_id[qid], labels[qid])
            classified[cat].append((by_id[qid], labels[qid], reasons))
    out = ["# Labeling triage", "",
           "_Contains rule quotes. Lives in `data/`; never commit it._", "",
           "The labeler agent labelled each question blind (no draft labels). It never edits gold fields or status; "
           "you decide every label.", "", "## Summary", "",
           "| class | questions | ids |", "|---|---|---|"]
    out += [f"| {CATEGORY_TITLES[c]} | {len(v)} | {', '.join(q.id for q, _, _ in v) or '-'} |" for c, v in classified.items()]
    out += ["", f"Labelled by the agent: {len(labels)}. Reserved for your own blind labelling (the agent did not see "
            f"them): {', '.join(reserved) or 'none'}.", ""]
    if problems:
        out += ["Import and verification notes:", ""] + [f"- {p}" for p in problems] + [""]
    out += [agreement_text, ""]
    for c, items in classified.items():
        out += [f"## {CATEGORY_TITLES[c]}", ""]
        out += [ln for q, f, r in items for ln in _block(q, f, c, r)] if items else ["none", ""]
    return "\n".join(out)
