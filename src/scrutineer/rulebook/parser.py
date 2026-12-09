"""Parse the Formula Student rulebook PDF (via ``pdftotext -layout``) into a rule hierarchy.

Adapted from the page/section parsing ideas of an earlier assistant (copied, not imported). Differences:
one record per rule instead of per section, page numbers, part headings that wrap or have a single space
(``CV Internal Combustion Engine`` / ``Vehicles (CVs)``), table/figure flags, cross-references, changelog.

Layout facts this parser relies on (checked against FS Rules 2027 v1.1):
  * headings and rule ids start in column 0; rule text and continuation lines are indented;
  * each page ends with a footer ``Formula Student Rules YYYY  Version V  N / TOTAL`` and starts with a
    running head (a chapter-style line followed by blank lines) that must be dropped.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from .ids import _PART_ALT, extract_rule_ids, normalize_rule_id, parent_id

_FOOTER_RE = re.compile(r"^Formula Student Rules \d{4}\s+Version\s+\S+\s+(\d+) / (\d+)\s*$")
# The id may be glued to its text when it is wide ("EV 4.10.10A green indicator ...").
_RULE_RE = re.compile(
    rf"^({_PART_ALT}) ?(\d+(?:\.\d+){{2,}})(?:(?:\s+|(?=[A-Za-z\[]))(\S.*?))?\s*$"
)
_SECTION_RE = re.compile(rf"^({_PART_ALT}) ?(\d+\.\d+)\s+(\S.*?)\s*$")
_CHAPTER_RE = re.compile(rf"^({_PART_ALT}) ?(\d+)\s+(\S.*?)\s*$")
_PART_RE = re.compile(rf"^({_PART_ALT})\s+(?!\d)(\S.*?)\s*$")
_TOC_RE = re.compile(rf"^\s*({_PART_ALT})(?: (\d+))? (\S.*?)\s*(?:\. ){{3,}}\.?\s*(\d+)\s*$")
_BODY_START_RE = re.compile(r"^A\s+Administrative Regulations\s*$")
_CHANGELOG_ROW_RE = re.compile(
    rf"^(?P<id>(?:{_PART_ALT}) ?\d+(?:\.\d+)*)?\s{{2,}}(?P<ver>\d+\.\d+)\s{{2,}}(?P<chg>\S.*?)\s*$"
)
_SOFT_HYPHEN_BREAK_RE = re.compile("­\\s*\n\\s*")
_TAG_RE = re.compile(r"\[([A-Z]{2,3}) ONLY\]")
_TABLE_CAPTION_RE = re.compile(r"^\s*Table (\d+):")
_FIGURE_CAPTION_RE = re.compile(r"^\s*Figure (\d+):")
_TABLE_REF_RE = re.compile(r"\bTable (\d+)\b")
_FIGURE_REF_RE = re.compile(r"\bFigure (\d+)\b")
_TABLE_ROW_RE = re.compile(r"\S {3,}\S")


@dataclass
class Node:
    id: str
    kind: str  # part | chapter | section | rule
    part: str
    title: str = ""  # headings only
    text: str = ""  # rules only (layout preserved, dedented)
    page: int = 0
    ord: int = 0
    parent_id: str | None = None
    tags: list[str] = field(default_factory=list)  # e.g. ["EV"] for "[EV ONLY]" (inherited from ancestors)
    has_table: bool = False
    table_ids: list[int] = field(default_factory=list)  # numbered table captions found inside the rule
    figure_ids: list[int] = field(default_factory=list)  # numbered figure captions found inside the rule
    figure_refs: list[int] = field(default_factory=list)  # "Figure N" mentioned in the text
    table_refs: list[int] = field(default_factory=list)


@dataclass
class ChangelogEntry:
    rule_id: str | None  # None = global change
    version: str
    change: str


@dataclass
class TocEntry:
    part: str
    number: str | None
    title: str
    page: int


@dataclass
class Edge:
    src: str
    dst: str
    resolved: bool


@dataclass
class Rulebook:
    nodes: list[Node]
    abbreviations: list[tuple[str, str]]
    changelog: list[ChangelogEntry]
    toc: list[TocEntry]
    edges: list[Edge]
    total_pages: int
    issues: list[str]  # parser-level warnings

    def by_id(self) -> dict[str, Node]:
        return {n.id: n for n in self.nodes}


def pdftotext_layout(pdf: Path) -> str:
    out = subprocess.run(
        ["pdftotext", "-layout", "-enc", "UTF-8", str(pdf), "-"],
        check=True,
        capture_output=True,
        text=True,
    )
    return out.stdout


def _clean(raw: str) -> tuple[list[tuple[str, int]], int]:
    """Drop page footers and running heads; tag every remaining line with its page number."""
    lines = raw.splitlines()
    out: list[tuple[str, int]] = []
    buffered: list[str] = []
    total = 0
    i = 0
    while i < len(lines):
        m = _FOOTER_RE.match(lines[i].strip())
        if not m:
            buffered.append(lines[i].rstrip())
            i += 1
            continue
        page, total = int(m.group(1)), int(m.group(2))
        out.extend((ln, page) for ln in buffered)
        buffered = []
        i += 1
        while i < len(lines) and not lines[i].strip():
            i += 1
        # Running head: a chapter-style line followed by a blank line. Real chapter headings are
        # preceded by one, so dropping exactly one such line is safe.
        if i + 1 < len(lines) and not lines[i + 1].strip() and _CHAPTER_RE.match(lines[i]):
            i += 1
    out.extend((ln, total) for ln in buffered)
    return out, total


def _dedent_block(first: str, rest: list[str]) -> str:
    indents = [len(ln) - len(ln.lstrip()) for ln in rest if ln.strip()]
    cut = min(indents) if indents else 0
    text = "\n".join([first] + [ln[cut:] for ln in rest]).strip("\n")
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _parse_abbreviations(lines: list[str]) -> list[tuple[str, str]]:
    """Two-column table of ``ABBR  meaning``; continuation lines extend the last entry."""
    split = None
    for line in lines:
        m = re.search(r"\S {2,}\S.* {2,}(\S+) {2,}\S", line)
        if m and len(line) > 40:
            split = m.start(1)
            break
    cols: list[list[list[str]]] = [[], []]
    for line in lines:
        if not line.strip():
            continue
        cut = split
        if split:
            for i in range(split - 3, split + 1):
                if 0 < i < len(line) and line[i - 1] == " " and re.match(r"^\S+ {2,}\S", line[i:]):
                    cut = i
                    break
        parts = [line[:cut], line[cut:]] if cut else [line, ""]
        for ci, part in enumerate(parts):
            if not part.strip():
                continue
            m = re.match(r"^(\S+) {2,}(\S.*)$", part.strip("\n"))
            if m and not part.startswith(" "):
                cols[ci].append([m.group(1), re.sub(r"\s+", " ", m.group(2)).strip()])
            elif cols[ci]:
                cols[ci][-1][1] += " " + re.sub(r"\s+", " ", part).strip()
    result = []
    for col in cols:
        for abbr, meaning in col:
            result.append((abbr, re.sub(r"(\w)- (\w)", r"\1\2", meaning)))
    return sorted(result, key=lambda e: e[0])


def _parse_changelog(lines: list[str]) -> list[ChangelogEntry]:
    entries: list[ChangelogEntry] = []
    for line in lines:
        if not line.strip() or line.strip().startswith("Rule") and "Version" in line:
            continue
        m = _CHANGELOG_ROW_RE.match(line)
        if m:
            rid = normalize_rule_id(m.group("id")) if m.group("id") else None
            entries.append(ChangelogEntry(rid, m.group("ver"), m.group("chg")))
        elif entries:  # wrapped change text
            entries[-1].change += " " + line.strip()
    return entries


def _parse_toc(lines: list[str]) -> list[TocEntry]:
    toc = []
    for line in lines:
        m = _TOC_RE.match(line)
        if m:
            toc.append(TocEntry(m.group(1), m.group(2), re.sub(r"\s+", " ", m.group(3)), int(m.group(4))))
    return toc


def _block_flags(node: Node) -> None:
    lines = node.text.splitlines()
    for ln in lines:
        if m := _TABLE_CAPTION_RE.match(ln):
            node.table_ids.append(int(m.group(1)))
        if m := _FIGURE_CAPTION_RE.match(ln):
            node.figure_ids.append(int(m.group(1)))
    body = [ln for ln in lines[1:] if ln.strip() and not ln.lstrip().startswith("▪")]
    rows = sum(1 for ln in body if _TABLE_ROW_RE.search(ln.strip()))
    node.has_table = bool(node.table_ids) or rows >= 3
    flat_no_captions = "\n".join(
        ln for ln in lines if not _TABLE_CAPTION_RE.match(ln) and not _FIGURE_CAPTION_RE.match(ln)
    )
    node.figure_refs = sorted({int(n) for n in _FIGURE_REF_RE.findall(flat_no_captions)})
    node.table_refs = sorted({int(n) for n in _TABLE_REF_RE.findall(flat_no_captions)})


def parse_text(raw: str) -> Rulebook:
    raw = _SOFT_HYPHEN_BREAK_RE.sub("", raw)
    cleaned, total_pages = _clean(raw)
    text_lines = [ln for ln, _ in cleaned]

    def find(pattern: str, start: int = 0) -> int | None:
        rx = re.compile(pattern)
        return next((i for i in range(start, len(text_lines)) if rx.match(text_lines[i])), None)

    body_start = find(_BODY_START_RE.pattern)
    if body_start is None:
        raise ValueError("Could not find the rule body ('A   Administrative Regulations').")
    changelog_at = find(r"^Changelog\s*$")
    abbrev_at = find(r"^Abbreviations\s*$")
    issues: list[str] = []
    if changelog_at is None or abbrev_at is None:
        issues.append("Changelog or Abbreviations heading not found.")
        changelog_at, abbrev_at = changelog_at or 0, abbrev_at or body_start

    toc = _parse_toc(text_lines[:changelog_at])
    changelog = _parse_changelog(text_lines[changelog_at + 1 : abbrev_at])
    abbreviations = _parse_abbreviations(
        [ln.replace("­", "-") for ln in text_lines[abbrev_at + 1 : body_start]]
    )

    part_titles = {t.part: t.title for t in toc if t.number is None}
    nodes: list[Node] = []
    chapter_tag: dict[str, list[str]] = {}
    cur_part, cur_chapter, cur_section = "", None, None
    rule: Node | None = None
    rule_first = ""
    rule_rest: list[str] = []
    seen: set[str] = set()
    heading: Node | None = None  # last heading, still open for a wrapped title line

    def add(node: Node) -> None:
        node.ord = len(nodes)
        if node.id in seen:
            issues.append(f"duplicate id {node.id} (page {node.page})")
        seen.add(node.id)
        nodes.append(node)

    def flush() -> None:
        nonlocal rule, rule_first, rule_rest
        if rule is not None:
            rule.text = _dedent_block(rule_first, rule_rest)
            _block_flags(rule)
            add(rule)
        rule, rule_first, rule_rest = None, "", []

    for idx in range(body_start, len(cleaned)):
        line, page = cleaned[idx]
        if not line or line[0].isspace():
            if heading is not None and line.strip() and rule is None:
                heading.title += " " + line.strip()
                heading.tags = _TAG_RE.findall(heading.title)
            elif not line.strip():
                heading = None
            if rule is not None:
                rule_rest.append(line)
            continue
        if m := _RULE_RE.match(line):
            flush()
            heading = None
            rule = Node(f"{m.group(1)} {m.group(2)}", "rule", m.group(1), page=page)
            rule_first = m.group(3) or ""
        elif m := _SECTION_RE.match(line):
            flush()
            cur_section = Node(f"{m.group(1)} {m.group(2)}", "section", m.group(1), m.group(3), page=page)
            cur_section.tags = _TAG_RE.findall(cur_section.title)
            add(cur_section)
            heading = cur_section
        elif m := _CHAPTER_RE.match(line):
            flush()
            part, num, title = m.group(1), m.group(2), m.group(3)
            cur_part = part
            cur_chapter = Node(f"{part} {num}", "chapter", part, title, page=page)
            cur_chapter.tags = _TAG_RE.findall(title)
            chapter_tag[cur_chapter.id] = cur_chapter.tags
            add(cur_chapter)
            heading = cur_chapter
        elif (m := _PART_RE.match(line)) and part_titles.get(m.group(1), "").startswith(m.group(2)[:12]):
            flush()
            add(Node(m.group(1), "part", m.group(1), part_titles[m.group(1)], page=page))
        elif rule is not None:
            # Column-0 text that is not a heading: keep it with the current rule and flag it.
            rule_rest.append(line)
            issues.append(f"column-0 text appended to {rule.id} (page {page}): {line[:60]!r}")
    flush()

    # Hierarchy: nearest existing ancestor by id structure.
    index = {n.id: n for n in nodes}
    for n in nodes:
        p = parent_id(n.id)
        while p is not None and p not in index:
            p = parent_id(p)
        n.parent_id = p
    for n in nodes:  # inherit applicability tags from ancestors
        tags = list(n.tags)
        anc = index.get(n.parent_id) if n.parent_id else None
        while anc is not None:
            tags.extend(anc.tags)
            anc = index.get(anc.parent_id) if anc.parent_id else None
        n.tags = sorted(set(tags))

    edges: list[Edge] = []
    for n in nodes:
        if n.kind != "rule":
            continue
        for dst in dict.fromkeys(extract_rule_ids(n.text)):
            if dst != n.id:
                edges.append(Edge(n.id, dst, dst in index))
    return Rulebook(nodes, abbreviations, changelog, toc, edges, total_pages, issues)


def parse_pdf(pdf: Path) -> Rulebook:
    return parse_text(pdftotext_layout(pdf))
