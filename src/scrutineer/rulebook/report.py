"""Extraction quality report for hand checking.

The full report quotes rule text, so it is written under ``data/`` (gitignored). ``summary()`` returns
a text-free version (ids and counts only) that is safe to paste anywhere.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Callable

from .ids import parent_id
from .parser import Node, Rulebook

SHORT_CHARS = 40
MAX_E5_TOKENS = 512


def _flat(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _last_int(rule_id: str) -> int:
    return int(rule_id.rsplit(".", 1)[-1].split(" ")[-1])


def analyse(rb: Rulebook, count_tokens: Callable[[str], int] | None = None) -> dict[str, object]:
    idx = rb.by_id()
    rules = [n for n in rb.nodes if n.kind == "rule"]
    a: dict[str, object] = {}
    a["counts"] = dict(Counter(n.kind for n in rb.nodes))
    a["rules_per_part"] = dict(Counter(n.part for n in rules))
    a["empty"] = [n.id for n in rules if not _flat(n.text)]
    a["short"] = [n.id for n in rules if 0 < len(_flat(n.text)) < SHORT_CHARS]
    a["table_captioned"] = [n.id for n in rules if n.table_ids]
    a["table_heuristic"] = [n.id for n in rules if n.has_table and not n.table_ids]
    a["figure_caption"] = [n.id for n in rules if n.figure_ids]
    a["figure_ref"] = [n.id for n in rules if n.figure_refs and not n.figure_ids]
    figs = {f for n in rules for f in n.figure_ids}
    a["figures_found"] = sorted(figs)
    a["soft_hyphens"] = [n.id for n in rules if "­" in n.text]
    a["unresolved_refs"] = [(e.src, e.dst) for e in rb.edges if not e.resolved]
    a["edge_count"] = len(rb.edges)

    # ID sequence gaps/duplicates per parent
    groups: dict[str, list[Node]] = defaultdict(list)
    for n in rb.nodes:
        if n.kind in ("rule", "section", "chapter") and n.parent_id:
            groups[n.parent_id].append(n)
    gaps: list[str] = []
    for pid, kids in groups.items():
        nums = [_last_int(k.id) for k in kids]
        if nums != sorted(nums):
            gaps.append(f"{pid}: out of order {[k.id for k in kids][:6]}")
        missing = sorted(set(range(1, max(nums) + 1)) - set(nums))
        if missing:
            gaps.append(f"{pid}: missing {missing[:8]}{' ...' if len(missing) > 8 else ''}")
    a["id_gaps"] = sorted(gaps)

    # TOC cross-check (chapters only)
    toc_ch = {f"{t.part} {t.number}": t for t in rb.toc if t.number}
    ch = {n.id: n for n in rb.nodes if n.kind == "chapter"}
    toc_issues = []
    for cid, t in toc_ch.items():
        chapter = ch.get(cid)
        if chapter is None:
            toc_issues.append(f"{cid}: in TOC, not parsed")
        elif _flat(chapter.title) != _flat(t.title):
            toc_issues.append(f"{cid}: title differs ({chapter.title!r} vs TOC {t.title!r})")
        elif chapter.page != t.page:
            toc_issues.append(f"{cid}: page {chapter.page} vs TOC {t.page}")
    toc_issues += [f"{cid}: parsed, not in TOC" for cid in ch if cid not in toc_ch]
    a["toc_issues"] = toc_issues

    # Changelog
    cl = rb.changelog
    a["changelog_entries"] = len(cl)
    a["changelog_versions"] = dict(Counter(c.version for c in cl))
    a["changelog_global"] = sum(1 for c in cl if c.rule_id is None)
    a["changelog_unmatched"] = sorted({c.rule_id for c in cl if c.rule_id and c.rule_id not in idx})
    direct = {c.rule_id for c in cl if c.rule_id in idx}
    changed = set()
    for r in rules:
        p: str | None = r.id
        while p is not None:
            if p in direct:
                changed.add(r.id)
                break
            p = parent_id(p)
    a["rules_changed_direct"] = sum(1 for r in rules if r.id in direct)
    a["rules_changed_incl_ancestor"] = len(changed)

    # Embedding length
    if count_tokens is not None:
        long = []
        for r in rules:
            tokens = count_tokens(f"passage: {r.id} {idx[r.parent_id].id if r.parent_id else ''}\n{_flat(r.text)}")
            if tokens > MAX_E5_TOKENS:
                long.append((r.id, tokens))
        a["over_token_limit"] = long
    a["parser_issues"] = rb.issues
    return a


def _ids(items: list[str], limit: int = 400) -> str:
    return ", ".join(items[:limit]) + (f" ... (+{len(items) - limit})" if len(items) > limit else "")


def summary(a: dict[str, object]) -> str:
    """Text-free summary (counts and ids only)."""
    c = a["counts"]
    assert isinstance(c, dict)
    lines = [
        f"nodes: {c}",
        f"rules per part: {a['rules_per_part']}",
        f"empty text: {len(a['empty'])} {a['empty']}",  # type: ignore[arg-type]
        f"short text (<{SHORT_CHARS} chars): {len(a['short'])}",  # type: ignore[arg-type]
        f"rules with numbered table caption: {len(a['table_captioned'])}",  # type: ignore[arg-type]
        f"rules with table-like layout, no caption: {len(a['table_heuristic'])}",  # type: ignore[arg-type]
        f"figures found: {len(a['figures_found'])}; rules with a caption: {len(a['figure_caption'])}; "  # type: ignore[arg-type]
        f"rules referencing a figure: {len(a['figure_ref'])}",  # type: ignore[arg-type]
        f"cross-ref edges: {a['edge_count']}, unresolved: {len(a['unresolved_refs'])}",  # type: ignore[arg-type]
        f"id gaps/out-of-order groups: {len(a['id_gaps'])}",  # type: ignore[arg-type]
        f"TOC mismatches: {len(a['toc_issues'])}",  # type: ignore[arg-type]
        f"changelog: {a['changelog_entries']} entries {a['changelog_versions']}, global {a['changelog_global']}, "
        f"unmatched ids {len(a['changelog_unmatched'])}",  # type: ignore[arg-type]
        f"rules changed: direct {a['rules_changed_direct']}, incl. ancestor section {a['rules_changed_incl_ancestor']}",
        f"soft hyphens left: {len(a['soft_hyphens'])}",  # type: ignore[arg-type]
        f"parser issues: {len(a['parser_issues'])}",  # type: ignore[arg-type]
    ]
    if "over_token_limit" in a:
        lines.append(f"rules over {MAX_E5_TOKENS} e5 tokens: {len(a['over_token_limit'])}")  # type: ignore[arg-type]
    return "\n".join(lines)


def render_markdown(rb: Rulebook, a: dict[str, object], meta: dict[str, str]) -> str:
    idx = rb.by_id()
    out = ["# Extraction quality report", "", "_Contains rule text excerpts. Lives in `data/`; never commit._", ""]
    out += ["## Source", ""] + [f"- {k}: `{v}`" for k, v in meta.items()] + ["", "## Summary", "", "```", summary(a), "```", ""]

    def section(title: str, ids: list[str], show_text: bool = True) -> None:
        out.extend([f"## {title} ({len(ids)})", ""])
        if not ids:
            out.extend(["none", ""])
            return
        for rid in ids:
            n = idx.get(rid)
            snippet = f" — p.{n.page}: `{_flat(n.text)[:110]}`" if (n and show_text) else ""
            out.append(f"- {rid}{snippet}")
        out.append("")

    section("Rules with empty text", a["empty"])  # type: ignore[arg-type]
    section("Rules with suspiciously short text", a["short"])  # type: ignore[arg-type]
    section("Rules with a numbered table caption (check column alignment)", a["table_captioned"], False)  # type: ignore[arg-type]
    section("Rules with table-like layout but no caption (check by hand)", a["table_heuristic"])  # type: ignore[arg-type]
    section("Figure-dependent rules: figure caption inside the rule", a["figure_caption"], False)  # type: ignore[arg-type]
    section("Figure-dependent rules: text refers to a figure", a["figure_ref"], False)  # type: ignore[arg-type]
    out += ["## ID sequence gaps / ordering (may be legitimate; each can also mean a missed rule)", ""]
    out += [f"- {g}" for g in a["id_gaps"]] or ["none"]  # type: ignore[attr-defined]
    out += ["", "## Unresolved cross-references", ""]
    out += [f"- {s} -> {d}" for s, d in a["unresolved_refs"]] or ["none"]  # type: ignore[attr-defined]
    out += ["", "## TOC cross-check", ""] + ([f"- {t}" for t in a["toc_issues"]] or ["none"])  # type: ignore[attr-defined]
    out += ["", "## Changelog ids not found in the rule tree", ""]
    out += [f"- {t}" for t in a["changelog_unmatched"]] or ["none"]  # type: ignore[attr-defined]
    out += ["", "## Parser warnings", ""] + ([f"- {t}" for t in a["parser_issues"]] or ["none"])  # type: ignore[attr-defined]
    if "over_token_limit" in a:
        out += ["", f"## Rules over {MAX_E5_TOKENS} e5 tokens (truncated when embedded)", ""]
        out += [f"- {r}: {t} tokens" for r, t in a["over_token_limit"]] or ["none"]  # type: ignore[attr-defined]
    return "\n".join(out) + "\n"
