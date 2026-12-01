"""SQLite storage for the parsed rulebook (``data/rulebook.db``, gitignored).

Tables: ``nodes`` (parts, chapters, sections, rules), ``edges`` (cross-references), ``changelog``,
``abbreviations``, ``meta`` and, after embedding, ``embeddings``. ``rules_fts`` is an FTS5 index over
breadcrumb + text of rules for BM25 search.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

from .abbrev import expansion_line
from .ids import parent_id
from .parser import Node, Rulebook

SCHEMA = """
CREATE TABLE nodes (
    id TEXT PRIMARY KEY, kind TEXT NOT NULL, part TEXT NOT NULL, parent_id TEXT,
    title TEXT NOT NULL, text TEXT NOT NULL, breadcrumb TEXT NOT NULL, page INTEGER NOT NULL,
    ord INTEGER NOT NULL, tags TEXT NOT NULL, has_table INTEGER NOT NULL,
    table_ids TEXT NOT NULL, figure_ids TEXT NOT NULL, figure_refs TEXT NOT NULL, table_refs TEXT NOT NULL
);
CREATE INDEX nodes_parent ON nodes(parent_id);
CREATE TABLE edges (src TEXT NOT NULL, dst TEXT NOT NULL, resolved INTEGER NOT NULL);
CREATE INDEX edges_src ON edges(src);
CREATE INDEX edges_dst ON edges(dst);
CREATE TABLE changelog (rule_id TEXT, version TEXT NOT NULL, change TEXT NOT NULL, matched INTEGER NOT NULL);
CREATE TABLE abbreviations (abbr TEXT PRIMARY KEY, meaning TEXT NOT NULL);
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE embeddings (id TEXT PRIMARY KEY, vec BLOB NOT NULL);
CREATE VIRTUAL TABLE rules_fts USING fts5(id UNINDEXED, body, tokenize='unicode61 remove_diacritics 2');
"""


def _breadcrumb(node: Node, index: dict[str, Node]) -> str:
    parts: list[str] = []
    p = index.get(node.parent_id) if node.parent_id else None
    while p is not None:
        parts.append(f"{p.id} {p.title}".strip())
        p = index.get(p.parent_id) if p.parent_id else None
    return " > ".join(reversed(parts))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def indexed_body(node_id: str, crumb: str, text: str, glossary: dict[str, str] | None) -> str:
    """Text indexed by FTS5 (the dense passage is built from the same pieces in retrieval/index.py)."""
    extra = expansion_line(f"{crumb}\n{text}", glossary) if glossary else ""
    return f"{node_id} {crumb}\n{text}" + (f"\n{extra}" if extra else "")


def write_db(
    rb: Rulebook, db_path: Path, meta: dict[str, str], expand_abbreviations: bool = True
) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    index = rb.by_id()
    glossary = dict(rb.abbreviations) if expand_abbreviations else None
    meta = {**meta, "fts_abbreviation_expansion": str(expand_abbreviations).lower()}
    con = sqlite3.connect(db_path)
    with con:
        con.executescript(SCHEMA)
        for n in rb.nodes:
            crumb = _breadcrumb(n, index)
            con.execute(
                "INSERT INTO nodes VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (n.id, n.kind, n.part, n.parent_id, n.title, n.text, crumb, n.page, n.ord,
                 json.dumps(n.tags), int(n.has_table), json.dumps(n.table_ids),
                 json.dumps(n.figure_ids), json.dumps(n.figure_refs), json.dumps(n.table_refs)),
            )
            if n.kind == "rule":
                con.execute("INSERT INTO rules_fts(id, body) VALUES (?,?)", (n.id, indexed_body(n.id, crumb, n.text, glossary)))
        con.executemany("INSERT INTO edges VALUES (?,?,?)", [(e.src, e.dst, int(e.resolved)) for e in rb.edges])
        con.executemany("INSERT INTO abbreviations VALUES (?,?)", rb.abbreviations)
        for c in rb.changelog:
            con.execute(
                "INSERT INTO changelog VALUES (?,?,?,?)",
                (c.rule_id, c.version, c.change, int(c.rule_id in index) if c.rule_id else 0),
            )
        con.executemany("INSERT INTO meta VALUES (?,?)", list(meta.items()))
    con.close()


def changed_versions(con: sqlite3.Connection, rule_id: str) -> dict[str, list[str]]:
    """Changelog versions touching ``rule_id`` directly and via an ancestor section/chapter.

    Derivation used for the benchmark flag ``rule_changed_recently``: True iff either list is non-empty.
    """
    direct = [r[0] for r in con.execute("SELECT version FROM changelog WHERE rule_id=?", (rule_id,))]
    via: list[str] = []
    p = parent_id(rule_id)
    while p is not None:
        via += [r[0] for r in con.execute("SELECT version FROM changelog WHERE rule_id=?", (p,))]
        p = parent_id(p)
    return {"direct": sorted(set(direct)), "ancestor": sorted(set(via))}
