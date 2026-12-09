"""Agent tools over the rulebook: ``search_rules``, ``get_rule``, ``follow_refs``.

Every tool result is plain text. ``RuleTools`` keeps the ids of rules whose text was actually returned to the
model (``seen``), which feeds the trajectory retrieval-recall metric. Tool descriptions contain no rule text.
"""

from __future__ import annotations

import dataclasses
import json
import re
from dataclasses import dataclass, field
from typing import Any

from ..llm.base import ToolSpec
from ..rulebook.ids import normalize_rule_id
from .index import RuleIndex

MAX_SECTION_CHARS = 9000
SNIPPET = 140

SEARCH_RULES = ToolSpec(
    "search_rules",
    "Search the rulebook for rules relevant to a query (hybrid keyword + semantic). Returns the most relevant "
    "rules with their ids, position in the rulebook and full text. Use specific terms from the question.",
    {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "What to look for, e.g. 'minimum wall thickness main hoop'."},
            "k": {"type": "integer", "description": "How many rules to return (default 5, max 10)."},
        },
        "required": ["query"],
    },
)
GET_RULE = ToolSpec(
    "get_rule",
    "Read a rule, a section, a chapter or an abbreviation by id (e.g. 'T 11.8.3', 'T 11.8', 'T 11', 'TSMS'). "
    "A rule returns its text and cross-references; a section returns all rules in it; a chapter or part "
    "returns its table of contents.",
    {
        "type": "object",
        "properties": {"rule_id": {"type": "string", "description": "e.g. 'EV 4.3.6' or 'T 3.2'."}},
        "required": ["rule_id"],
    },
)
FOLLOW_REFS = ToolSpec(
    "follow_refs",
    "For a rule, return the rules it refers to (with text) and the rules that refer to it (ids and a snippet). "
    "Use it when a rule says 'see X' or when an exception may be defined elsewhere.",
    {
        "type": "object",
        "properties": {"rule_id": {"type": "string", "description": "Rule id, e.g. 'T 11.8.3'."}},
        "required": ["rule_id"],
    },
)
TOOLS = {"search_rules": SEARCH_RULES, "get_rule": GET_RULE, "follow_refs": FOLLOW_REFS}


@dataclass
class ToolLog:
    name: str
    arguments: dict[str, Any]
    returned_ids: list[str]
    result_chars: int


@dataclass
class RuleTools:
    index: RuleIndex
    enabled: tuple[str, ...] = ("search_rules", "get_rule", "follow_refs")
    part: str | None = None  # restricts search_rules to one rulebook part; get_rule/follow_refs stay unrestricted
    seen: list[str] = field(default_factory=list)  # ids whose text was returned, in order, no duplicates
    log: list[ToolLog] = field(default_factory=list)

    def specs(self) -> list[ToolSpec]:
        specs = [TOOLS[n] for n in self.enabled]
        if self.part is not None:
            note = (f" Restricted to part {self.part}: it only returns rules whose id starts with '{self.part} '. "
                    "Use get_rule and follow_refs to read rules in other parts.")
            specs = [dataclasses.replace(sp, description=sp.description + note) if sp.name == "search_rules" else sp
                     for sp in specs]
        return specs

    # -- helpers ---------------------------------------------------------------------------------------
    def _node(self, rid: str) -> tuple[str, str, str, str, int, bool, list[int], list[int]] | None:
        rows = self.index.q(
            "SELECT kind, title, text, breadcrumb, page, has_table, figure_ids, figure_refs FROM nodes WHERE id=?",
            (rid,),
        )
        if not rows:
            return None
        row = rows[0]
        return (row[0], row[1], row[2], row[3], row[4], bool(row[5]), json.loads(row[6]), json.loads(row[7]))

    def _render_rule(self, rid: str) -> str:
        kind, title, text, crumb, page, has_table, fig_caps, fig_refs = self._node(rid)  # type: ignore[misc]
        notes = []
        if has_table:
            notes.append("contains a table (text extracted from the PDF layout, columns may be misaligned)")
        figs = sorted(set(fig_caps) | set(fig_refs))
        if figs:
            notes.append("refers to " + ", ".join(f"Figure {n}" for n in figs) + " (figures are not available as text)")
        note = f"\n[note: {'; '.join(notes)}]" if notes else ""
        return f"[{rid}] ({crumb}; p.{page})\n{text}{note}"

    def _mark_seen(self, ids: list[str]) -> None:
        for i in ids:
            if i not in self.seen:
                self.seen.append(i)

    def _children(self, rid: str) -> list[tuple[str, str, str, str]]:
        return self.index.q("SELECT id, kind, title, text FROM nodes WHERE parent_id=? ORDER BY ord", (rid,))

    def _suggest(self, rid: str) -> str:
        prefix = rid.rsplit(".", 1)[0] if "." in rid else rid.split(" ")[0]
        rows = self.index.q("SELECT id FROM nodes WHERE id LIKE ? ORDER BY ord LIMIT 8", (prefix + "%",))
        return ", ".join(r[0] for r in rows)

    # -- tools -----------------------------------------------------------------------------------------
    def search_rules(self, query: str, k: int | None = None) -> tuple[str, list[str]]:
        hits = self.index.search(query, k if k is None else int(k), part=self.part)
        if not hits:
            return "No matching rules.", []
        return "\n\n".join(self._render_rule(h.id) for h in hits), [h.id for h in hits]

    def get_rule(self, rule_id: str) -> tuple[str, list[str]]:
        rid = normalize_rule_id(rule_id)
        abbr_rows = self.index.q("SELECT meaning FROM abbreviations WHERE abbr=?", (rule_id.strip(),))
        abbr = abbr_rows[0] if abbr_rows else None
        node = self._node(rid)
        if node is None:
            if abbr:
                return f"{rule_id.strip()}: {abbr[0]}", []
            hint = self._suggest(rid)
            return f"No rule, section or chapter with id '{rule_id}'." + (f" Nearby ids: {hint}." if hint else ""), []
        kind = node[0]
        if kind == "rule":
            refs = self.index.q("SELECT dst FROM edges WHERE src=? AND resolved=1", (rid,))
            extra = f"\nRefers to: {', '.join(r[0] for r in refs)}" if refs else ""
            return self._render_rule(rid) + extra, [rid]
        children = self._children(rid)
        if kind == "section":
            parts, ids, size = [f"{rid} {node[1]}"], [], 0
            for cid, ckind, _, _ in children:
                if ckind != "rule":
                    continue
                block = self._render_rule(cid)
                if size + len(block) > MAX_SECTION_CHARS:
                    parts.append("[section truncated; use get_rule on a specific rule id for the rest]")
                    break
                parts.append(block)
                ids.append(cid)
                size += len(block)
            return "\n\n".join(parts), ids
        lines = [f"{rid} {node[1]}"] + [f"  {cid}  {title}" for cid, _, title, _ in children]
        return "\n".join(lines), []

    def follow_refs(self, rule_id: str) -> tuple[str, list[str]]:
        rid = normalize_rule_id(rule_id)
        if self._node(rid) is None:
            return f"No rule with id '{rule_id}'.", []
        out_ids = [r[0] for r in self.index.q("SELECT dst FROM edges WHERE src=? AND resolved=1", (rid,))]
        in_ids = [r[0] for r in self.index.q("SELECT src FROM edges WHERE dst=?", (rid,))]
        shown: list[str] = []
        parts = []
        if out_ids:
            blocks = []
            for oid in out_ids[:8]:
                n = self._node(oid)
                if n and n[0] == "rule":
                    blocks.append(self._render_rule(oid))
                    shown.append(oid)
                elif n:
                    blocks.append(f"[{oid}] {n[1]} ({n[0]}; use get_rule to read it)")
            parts.append("Refers to:\n" + "\n\n".join(blocks))
        else:
            parts.append("Refers to: nothing.")
        if in_ids:
            lines = []
            for iid in in_ids[:12]:
                text = (self._node(iid) or ("", "", "", "", 0, False, [], []))[2]
                lines.append(f"  [{iid}] {re.sub(r'\s+', ' ', text)[:SNIPPET]}...")
            parts.append("Referred to by (snippets only; use get_rule to read):\n" + "\n".join(lines))
        else:
            parts.append("Referred to by: nothing.")
        return "\n\n".join(parts), shown

    def execute(self, name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
        """Run a tool; returns (result text, is_error)."""
        if name not in self.enabled:
            return f"Unknown tool '{name}'.", True
        try:
            if name == "search_rules":
                text, ids = self.search_rules(str(arguments["query"]), arguments.get("k"))
            elif name == "get_rule":
                text, ids = self.get_rule(str(arguments["rule_id"]))
            else:
                text, ids = self.follow_refs(str(arguments["rule_id"]))
        except (KeyError, ValueError, TypeError) as e:
            return f"Invalid arguments for {name}: {e}", True
        self._mark_seen(ids)
        self.log.append(ToolLog(name, arguments, ids, len(text)))
        return text, False
