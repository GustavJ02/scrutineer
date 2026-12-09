"""Blind review sheets and independent labels.

``render_blind_sheet`` writes the questions and the text of the draft gold rules plus the rules they cross-
reference (merged and in rulebook order, so the draft gold set cannot be read off the sheet), with empty fields
for the reviewer's verdict, short answer and rule ids. ``parse_sheet`` reads the filled-in sheet,
``add_labels`` stores it as a separate ``labels`` entry and ``agreement`` compares it with the draft (gold) labels.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..rulebook.ids import normalize_rule_id
from ..verdicts import prompt_block
from .benchmark import Label, Question, load_questions
from .normalize import exact_match

VERDICT_VALUES = ("allowed", "not_allowed", "not_specified")
SCENARIO_CHECK = "Is any fact needed for the verdict missing from the scenario?"
_NONE_WORDS = {"", "null", "none", "n/a", "na", "-", "not_applicable"}


# ---------------------------------------------------------------------------------------------- rendering
def _rule_block(con: sqlite3.Connection, rid: str) -> str:
    page, text, has_table, fig_caps, fig_refs = con.execute(
        "SELECT page, text, has_table, figure_ids, figure_refs FROM nodes WHERE id=?", (rid,)
    ).fetchone()
    notes = []
    if has_table:
        notes.append("contains a table; extracted text, check the PDF")
    figs = sorted(set(json.loads(fig_caps)) | set(json.loads(fig_refs)))
    if figs:
        notes.append("refers to " + ", ".join(f"Figure {n}" for n in figs))
    note = f" [{'; '.join(notes)}]" if notes else ""
    body = [f"> {ln}" for ln in re.sub(r"\n{2,}", "\n", text).splitlines()]
    return "\n".join([f"> **{rid}** (PDF p.{page}){note}", ">", *body, ""])


def reading_pool(con: sqlite3.Connection, gold: list[str]) -> tuple[list[str], list[str]]:
    """Rule ids to show (gold plus the rules they cite, in rulebook order) and cited non-rule nodes."""
    ids = set(gold)
    others: set[str] = set()
    for g in gold:
        for (dst,) in con.execute("SELECT dst FROM edges WHERE src=? AND resolved=1", (g,)):
            kind = con.execute("SELECT kind FROM nodes WHERE id=?", (dst,)).fetchone()[0]
            (ids if kind == "rule" else others).add(dst)
    ordered = [r[0] for r in con.execute("SELECT id FROM nodes WHERE kind='rule' ORDER BY ord") if r[0] in ids]
    return ordered, sorted(others)


INSTRUCTIONS = """\
# Blind review sheet

The draft verdicts, answers and gold rule ids are hidden. For each question, read the text below and fill in the
fields below it. The text is the draft gold rules, the rules they cross-reference{extra}, merged and shown in
rulebook order, so which rules the draft relied on is not shown. The draft may have missed relevant rules, so
search the PDF too.

- `verdict`: `allowed`, `not_allowed` or `not_specified` (leave empty for tier-1 lookups), under the definitions
  below (the same ones the models get; the corpus is the rules PDF only, see `benchmark/README.md`):
{definitions}
- `missing_fact` (tiers 2-4): {scenario_check} Write `no` if nothing is missing, otherwise name the missing
  fact (for example "the tire diameter"). A scenario that lacks a fact the applicable rules depend on must be
  fixed or dropped. Empty means "not answered". The question text counts as the scenario when there is none.
- `short_answer`: for tier-1 lookups, only the value with its unit (e.g. `25 mm`); otherwise optional.
- `rule_ids`: comma-separated leaf rule ids that justify your verdict, e.g. `T 11.8.3, T 11.9.1`. Write `none` if
  no rule needs to be checked (only for `not_specified`). Empty means "not answered".

Edit only the text after each colon. Import with `python scripts/import_labels.py <this file>`.
"""


def make_search_hits(index: Any, n: int) -> Callable[[Question], list[str]]:
    """Top search hits for a question that are not draft gold rules, to mix into a blind sheet."""

    def hits(q: Question) -> list[str]:
        gold = set(q.gold_rule_ids)
        found = [h.id for h in index.search(q.question + (" " + q.scenario if q.scenario else ""), 10)]
        return [r for r in found if r not in gold][:n]

    return hits


def render_question_sheet(q: Question, con: sqlite3.Connection, extra_hits: Callable[[Question], list[str]] | None = None) -> str:
    """One question for the labeler agent: question, scenario and rule text, nothing else. No reviewer instructions
    (they mention the draft), no label fields. The rules are mixed exactly as in the blind sheet."""
    pool, others = reading_pool(con, q.gold_rule_ids)
    if extra_hits:
        more = {r for r in extra_hits(q) if r not in pool}
        pool = [r[0] for r in con.execute("SELECT id FROM nodes WHERE kind='rule' ORDER BY ord") if r[0] in set(pool) | more]
    out = [f"## {q.id} · tier {q.tier}", "", f"**Question:** {q.question}", ""]
    if q.scenario:
        out += [f"**Scenario:** {q.scenario}", ""]
    out += ["### Rule text (a starting point, not the full set)", ""]
    out += [_rule_block(con, r) for r in pool] or ["(none pre-selected; search the rulebook)", ""]
    if others:
        out += [f"_Also cited by these rules (not expanded): {', '.join(others)}_", ""]
    return "\n".join(out)


def write_sheets(workspace: Path, questions: list[Question], reserved: set[str], con: sqlite3.Connection,
                 extra_hits: Callable[[Question], list[str]] | None = None) -> list[str]:
    """Write ``q/<id>.md`` for every question that is not reserved. Only those files are written or replaced: sheets of
    other question files (another batch) in the same workspace are never touched. Returns the ids written."""
    (workspace / "q").mkdir(parents=True, exist_ok=True)
    written = []
    for q in questions:
        if q.id not in reserved:
            (workspace / "q" / f"{q.id}.md").write_text(render_question_sheet(q, con, extra_hits))
            written.append(q.id)
    return written


def select_ids(sheets: list[str], question_ids: list[str], reserved: set[str], requested: list[str] | None) -> list[str]:
    """Which questions a labeler run may label: those with a sheet that belong to the question file. Reserved ids and
    ids of another question file are refused, whatever was requested."""
    ids = requested if requested else [i for i in sheets if i in set(question_ids)]
    foreign = [i for i in ids if i not in question_ids]
    nosheet = [i for i in ids if i not in sheets]
    blocked = sorted(set(ids) & reserved)
    if foreign or nosheet or blocked:
        raise ValueError(f"not in this question file: {foreign}; no sheet: {nosheet}; reserved (never labelled): {blocked}")
    return ids


def render_blind_sheet(
    questions: list[Question],
    con: sqlite3.Connection,
    extra_hits: Callable[[Question], list[str]] | None = None,
) -> str:
    """``extra_hits(q)`` returns additional rule ids (e.g. top search hits) to mix into the shown rules. Without
    them, a gold rule that cites nothing makes the shown set equal to the draft gold set."""
    extra_text = ", and a few search hits for the question" if extra_hits else ""
    out = [INSTRUCTIONS.format(extra=extra_text, definitions=prompt_block(), scenario_check=SCENARIO_CHECK)]
    for q in questions:
        out += [f"## {q.id} · tier {q.tier}", "", f"**Question:** {q.question}", ""]
        if q.scenario:
            out += [f"**Scenario:** {q.scenario}", ""]
        pool, others = reading_pool(con, q.gold_rule_ids)
        if extra_hits:
            more = {r for r in extra_hits(q) if r not in pool}
            pool = [r[0] for r in con.execute("SELECT id FROM nodes WHERE kind='rule' ORDER BY ord") if r[0] in set(pool) | more]
        out += ["### Rule text", ""]
        if pool:
            out += [_rule_block(con, r) for r in pool]
        else:
            out += ["(no rule text pre-selected; search the PDF)", ""]
        if others:
            out += [f"_Also cited by these rules (not expanded): {', '.join(others)}_", ""]
        fields = ["- verdict:", "- short_answer:", "- rule_ids:"] + (["- missing_fact:"] if q.tier >= 2 else [])
        out += ["### Your labels", "", *fields, "", "---", ""]
    return "\n".join(out)


# ------------------------------------------------------------------------------------------------ parsing
@dataclass
class ParsedLabel:
    verdict: str | None  # None for tier 1 or unanswered
    short_answer: str | None
    rule_ids: list[str] | None
    missing_fact: str | None = None  # None: not answered; "none": nothing is missing; else the missing fact
    confidence: str | None = None  # labeler agent only
    flags: list[str] | None = None
    recommendation: str | None = None
    answered: bool = True


def parse_sheet(text: str, questions: list[Question]) -> tuple[dict[str, ParsedLabel], list[str]]:
    """Returns (labels by question id, problems). Questions with all fields empty are left out."""
    tiers = {q.id: q.tier for q in questions}
    labels: dict[str, ParsedLabel] = {}
    problems: list[str] = []
    for chunk in re.split(r"^## ", text, flags=re.M)[1:]:
        qid = chunk.split(" ", 1)[0].strip()
        if qid not in tiers:
            problems.append(f"unknown question id {qid!r}")
            continue

        def field_of(name: str, chunk: str = chunk) -> str | None:
            m = re.search(rf"^- {name}:[ \t]*(.*)$", chunk, flags=re.M)
            return m.group(1).strip().strip("`") if m else None

        verdict_raw, short_raw, ids_raw = field_of("verdict"), field_of("short_answer"), field_of("rule_ids")
        if verdict_raw is None or short_raw is None or ids_raw is None:
            problems.append(f"{qid}: a field line (verdict / short_answer / rule_ids) is missing")
            continue
        missing_raw = field_of("missing_fact")  # optional: absent in sheets made before the check existed
        if not (verdict_raw or short_raw or ids_raw or missing_raw):
            continue  # not labelled
        v = verdict_raw.lower().replace(" ", "_")
        if tiers[qid] == 1:
            verdict: str | None = None
            if v not in _NONE_WORDS:
                problems.append(f"{qid}: tier-1 questions have no verdict; ignoring {verdict_raw!r}")
        elif v in VERDICT_VALUES:
            verdict = v
        elif v == "":
            verdict = None  # tiers 2-4 with only the other fields filled in: no verdict given
        else:
            problems.append(f"{qid}: verdict {verdict_raw!r} is not one of {VERDICT_VALUES}")
            continue
        ids: list[str] | None
        if ids_raw == "":
            ids = None
        elif ids_raw.lower() in {"none", "(none)"}:
            ids = []
        else:
            ids = list(dict.fromkeys(normalize_rule_id(x) for x in re.split(r"[,;]", ids_raw) if x.strip()))
        missing: str | None = None
        if missing_raw:
            missing = "none" if missing_raw.lower().strip(" .") in {"no", "none", "n/a", "na", "nothing", "-"} else missing_raw
        labels[qid] = ParsedLabel(verdict, short_raw or None, ids, missing)
    return labels, problems


def add_labels(path: Path, labels: dict[str, ParsedLabel], by: str) -> int:
    """Store ``labels`` as the entry ``by`` (replacing a previous entry by the same annotator). Touches nothing
    else: gold fields, source and status stay as they are."""
    qs = load_questions([path])
    n = 0
    for q in qs:
        if q.id in labels:
            lab = labels[q.id]
            q.labels = [x for x in q.labels if x.by != by] + [
                Label(by=by, verdict=lab.verdict, short_answer=lab.short_answer, rule_ids=lab.rule_ids,  # type: ignore[arg-type]
                      missing_fact=lab.missing_fact, confidence=lab.confidence, flags=lab.flags,  # type: ignore[arg-type]
                      recommendation=lab.recommendation)  # type: ignore[arg-type]
            ]
            n += 1
    path.write_text("".join(q.model_dump_json() + "\n" for q in qs))
    return n


# ---------------------------------------------------------------------------------------------- agreement
@dataclass
class Agreement:
    by: str
    n_questions: int = 0
    verdict_pairs: list[tuple[str, str, str]] = field(default_factory=list)  # (id, draft, reviewer)
    tier1: list[tuple[str, str, str, bool]] = field(default_factory=list)  # (id, draft, reviewer, match)
    ids: list[tuple[str, list[str], list[str]]] = field(default_factory=list)  # (id, draft, reviewer)
    gaps_checked: int = 0  # questions where the reviewer answered the scenario check
    gaps: list[tuple[str, str]] = field(default_factory=list)  # (id, missing fact) flagged by the reviewer


def agreement(questions: list[Question], by: str) -> Agreement:
    """Compare reviewer ``by`` with the draft labels (gold fields) of ``claude_draft`` questions."""
    a = Agreement(by)
    for q in questions:
        lab = next((x for x in q.labels if x.by == by), None)
        if lab is None or q.source != "claude_draft":
            continue
        a.n_questions += 1
        if lab.missing_fact is not None:
            a.gaps_checked += 1
            if lab.missing_fact != "none":
                a.gaps.append((q.id, lab.missing_fact))
        if q.tier >= 2 and lab.verdict is not None and q.gold_verdict is not None:
            a.verdict_pairs.append((q.id, q.gold_verdict, lab.verdict))
        if q.tier == 1 and lab.short_answer:
            a.tier1.append((q.id, q.gold_answer, lab.short_answer, exact_match(lab.short_answer, q.gold_answer, q.accepted_answers)))
        if lab.rule_ids is not None:
            a.ids.append((q.id, q.gold_rule_ids, lab.rule_ids))
    return a


def cohen_kappa(pairs: list[tuple[str, str, str]]) -> float | None:
    n = len(pairs)
    if n == 0:
        return None
    po = sum(d == r for _, d, r in pairs) / n
    dc, rc = Counter(d for _, d, _ in pairs), Counter(r for _, _, r in pairs)
    pe = sum(dc[k] * rc[k] for k in set(dc) | set(rc)) / n**2
    return None if pe == 1 else (po - pe) / (1 - pe)


def render_agreement(a: Agreement) -> str:
    out = [f"# Agreement of `{a.by}` with the claude_draft labels", "", f"Labelled questions compared: {a.n_questions}", ""]
    vp = a.verdict_pairs
    if vp:
        agree = sum(d == r for _, d, r in vp)
        k = cohen_kappa(vp)
        out += [f"## Verdicts (tiers 2-4): {agree}/{len(vp)} agree ({agree / len(vp):.0%}); Cohen's kappa "
                + (f"{k:.2f}" if k is not None else "undefined"), ""]
        values = list(VERDICT_VALUES)
        out += ["| draft \\ " + a.by + " | " + " | ".join(values) + " |", "|---|" + "---|" * len(values)]
        for d in values:
            out.append(f"| {d} | " + " | ".join(str(sum(1 for _, dd, rr in vp if dd == d and rr == r)) for r in values) + " |")
        out += [""]
        for d in values:
            rows = [x for x in vp if x[1] == d]
            if rows:
                out.append(f"- draft `{d}`: {sum(1 for _, _, r in rows if r == d)}/{len(rows)} confirmed")
        out += ["", "Disagreements:"] + [f"- {i}: draft `{d}`, {a.by} `{r}`" for i, d, r in vp if d != r] + [""]
        if all(d == r for _, d, r in vp):
            out[-2:] = ["Disagreements: none", ""]
    else:
        out += ["## Verdicts: none labelled", ""]
    if a.tier1:
        agree = sum(m for *_, m in a.tier1)
        out += [f"## Tier-1 short answers (normalised exact match): {agree}/{len(a.tier1)} agree", ""]
        out += [f"- {i}: draft `{d}`, {a.by} `{r}`" for i, d, r, m in a.tier1 if not m] or ["Disagreements: none"]
        out += [""]
    if a.ids:
        same = sum(set(d) == set(r) for _, d, r in a.ids)
        jac = [len(set(d) & set(r)) / len(set(d) | set(r)) if (d or r) else 1.0 for _, d, r in a.ids]
        out += [f"## Rule ids: {same}/{len(a.ids)} identical sets; mean Jaccard {sum(jac) / len(jac):.2f}", ""]
        for i, draft_ids, other_ids in a.ids:
            if set(draft_ids) != set(other_ids):
                out.append(f"- {i}: draft-only {sorted(set(draft_ids) - set(other_ids)) or '-'}, "
                           f"{a.by}-only {sorted(set(other_ids) - set(draft_ids)) or '-'}")
        out += [""]
    if a.gaps_checked:
        out += [f"## Scenario completeness: {a.gaps_checked} checked, {len(a.gaps)} flagged (each must be fixed or dropped)", ""]
        out += [f"- {i}: missing {fact}" for i, fact in a.gaps] or ["none flagged"]
        out += [""]
    return "\n".join(out)


# --------------------------------------------------------------------------------------- pairwise agreement
DRAFT = "claude_draft"


@dataclass
class Annotation:
    verdict: str | None
    short_answer: str | None
    rule_ids: list[str] | None
    accepted: list[str]  # other accepted short answers (only the draft side has any)


def annotation(q: Question, who: str) -> Annotation | None:
    """What annotator ``who`` said about ``q``: the draft is the gold fields of a ``claude_draft`` question, every
    other annotator is its ``labels`` entry. None if that annotator did not label the question."""
    if who == DRAFT:
        if q.source != DRAFT:
            return None
        return Annotation(q.gold_verdict, q.gold_answer if q.tier == 1 else None, list(q.gold_rule_ids), q.accepted_answers)
    lab = next((x for x in q.labels if x.by == who), None)
    return None if lab is None else Annotation(lab.verdict, lab.short_answer, lab.rule_ids, [])


@dataclass
class PairResult:
    a: str
    b: str
    n: int = 0  # questions both annotated
    verdicts: list[tuple[str, str, str]] = field(default_factory=list)  # (id, a's, b's) tiers 2-4
    tier1: list[tuple[str, bool]] = field(default_factory=list)  # (id, same normalised short answer)
    ids: list[tuple[str, float, bool]] = field(default_factory=list)  # (id, Jaccard, identical sets)


def pairwise_agreement(questions: list[Question], whos: list[str]) -> list[PairResult]:
    out: list[PairResult] = []
    for i, a in enumerate(whos):
        for b in whos[i + 1 :]:
            r = PairResult(a, b)
            for q in questions:
                x, y = annotation(q, a), annotation(q, b)
                if x is None or y is None:
                    continue
                r.n += 1
                if q.tier >= 2 and x.verdict is not None and y.verdict is not None:
                    r.verdicts.append((q.id, x.verdict, y.verdict))
                if q.tier == 1 and x.short_answer and y.short_answer:
                    r.tier1.append((q.id, exact_match(x.short_answer, y.short_answer, x.accepted + y.accepted)))
                if x.rule_ids is not None and y.rule_ids is not None:
                    sx, sy = set(x.rule_ids), set(y.rule_ids)
                    r.ids.append((q.id, len(sx & sy) / len(sx | sy) if (sx or sy) else 1.0, sx == sy))
            out.append(r)
    return out


def render_pairwise(results: list[PairResult]) -> str:
    rows = ["| pair | both labelled | verdict agreement (tiers 2-4) | kappa | tier-1 answers | rule-id sets identical | mean Jaccard |",
            "|---|---|---|---|---|---|---|"]
    notes: list[str] = []
    for r in results:
        if r.n == 0:
            rows.append(f"| {r.a} vs {r.b} | 0 | - | - | - | - | - |")
            continue
        va = sum(x == y for _, x, y in r.verdicts)
        k = cohen_kappa(r.verdicts)
        t1 = sum(m for _, m in r.tier1)
        idn = sum(same for *_, same in r.ids)
        jac = sum(j for _, j, _ in r.ids) / len(r.ids) if r.ids else None
        verdict_cell = f"{va}/{len(r.verdicts)}" + (f" ({va / len(r.verdicts):.0%})" if r.verdicts else "")
        kappa_cell = f"{k:.2f}" if k is not None else "n/a"
        jac_cell = f"{jac:.2f}" if jac is not None else "-"
        rows.append(f"| {r.a} vs {r.b} | {r.n} | {verdict_cell} | {kappa_cell} | {t1}/{len(r.tier1)} | {idn}/{len(r.ids)} | {jac_cell} |")
        for qid, x, y in r.verdicts:
            if x != y:
                notes.append(f"- {r.a} vs {r.b}, {qid}: `{x}` vs `{y}`")
    return "\n".join(["## Pairwise agreement", "", *rows, "", *(["Verdict disagreements:", *notes, ""] if notes else [])])
