"""Embedding the rules into the DB and hybrid search over them (dense + FTS5 BM25, fused with RRF)."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from ..rulebook.abbrev import expansion_line
from ..rulebook.ids import extract_rule_ids
from .embeddings import Embedder
from .settings import RetrievalSettings


def passage_text(node_id: str, breadcrumb: str, text: str, glossary: dict[str, str] | None = None) -> str:
    """Dense passage: breadcrumb, id, flat rule text, then (optionally) the abbreviation expansion line."""
    flat = re.sub(r"\s+", " ", text)
    extra = expansion_line(f"{breadcrumb}\n{flat}", glossary) if glossary else ""
    return f"{breadcrumb}\n{node_id} {flat}" + (f"\n{extra}" if extra else "")


def embed_rules(db: Path, embedder: Embedder, settings: RetrievalSettings, versions: dict[str, str]) -> int:
    con = sqlite3.connect(db)
    rows = con.execute("SELECT id, breadcrumb, text FROM nodes WHERE kind='rule' ORDER BY ord").fetchall()
    glossary = dict(con.execute("SELECT abbr, meaning FROM abbreviations").fetchall()) if settings.expand_abbreviations else None
    mat = embedder.embed_passages([passage_text(i, b, t, glossary) for i, b, t in rows])
    h = hashlib.sha256()
    with con:
        con.execute("DELETE FROM embeddings")
        for (rid, _, _), vec in zip(rows, mat, strict=True):
            blob = vec.astype(np.float32).tobytes()
            h.update(blob)
            con.execute("INSERT INTO embeddings VALUES (?,?)", (rid, blob))
        meta = {
            "embedding_settings": json.dumps(settings.model_dump(), sort_keys=True),
            "embedding_dim": str(mat.shape[1]),
            "embedding_versions": json.dumps(versions, sort_keys=True),
            "embeddings_sha256": h.hexdigest(),
        }
        con.executemany("INSERT OR REPLACE INTO meta VALUES (?,?)", list(meta.items()))
    con.close()
    return len(rows)


@dataclass(frozen=True)
class Hit:
    id: str
    score: float
    dense_rank: int | None
    bm25_rank: int | None
    exact: bool = False


def _fts_query(query: str) -> str | None:
    toks = [t for t in re.findall(r"[A-Za-z0-9]+", query) if len(t) > 1 or t.isdigit()]
    return " OR ".join(f'"{t}"' for t in dict.fromkeys(toks)) or None


FINGERPRINT_KEYS = ("pdf_sha256", "rulebook_version", "embeddings_sha256", "embedding_settings", "embedding_versions",
                    "table_overrides_sha256")


def fingerprint_of(meta: Mapping[str, str]) -> str:
    """Hash of everything that determines retrieval results, from the DB's meta table."""
    return hashlib.sha256(json.dumps({k: meta.get(k) for k in FINGERPRINT_KEYS}, sort_keys=True).encode()).hexdigest()


def meta_of(con: sqlite3.Connection) -> dict[str, str]:
    return dict(con.execute("SELECT key, value FROM meta").fetchall())


def recall_from_ranking(top: list[str], gold: list[str], ks: tuple[int, ...] = (5, 10, 20)) -> dict[int, float]:
    """Recall@k of a stored ranking against gold ids. Stored rankings let a run be rescored when the gold changes."""
    return {k: len(set(top[:k]) & set(gold)) / len(gold) for k in ks} if gold else {}


class RuleIndex:
    def __init__(self, db: Path, embedder: Embedder, settings: RetrievalSettings) -> None:
        self.con = sqlite3.connect(db, check_same_thread=False)
        self._lock = threading.Lock()  # one connection and one embedder shared by worker threads
        self.embedder = embedder
        self.settings = settings
        rows = self.con.execute("SELECT id, vec FROM embeddings ORDER BY rowid").fetchall()
        if not rows:
            raise RuntimeError("No embeddings in the DB: run scripts/build_index.py --embed")
        self.ids = [r[0] for r in rows]
        self.matrix: npt.NDArray[np.float32] = np.stack([np.frombuffer(r[1], dtype=np.float32) for r in rows])
        self.meta = dict(self.con.execute("SELECT key, value FROM meta").fetchall())
        self.rule_set = set(self.ids)
        self._part_of = [i.split(" ")[0] for i in self.ids]

    def q(self, sql: str, params: tuple[object, ...] = ()) -> list[tuple[Any, ...]]:
        with self._lock:
            return self.con.execute(sql, params).fetchall()

    def fingerprint(self) -> str:
        """Hash of everything that determines retrieval results (goes into the run's config hash)."""
        return fingerprint_of(self.meta)

    def search(self, query: str, k: int | None = None, part: str | None = None, mode: str = "hybrid") -> list[Hit]:
        """Hybrid search; ``part`` (e.g. \"T\") restricts the results to rules of that rulebook part. ``mode="bm25"``
        skips the dense half (no embedding model is used); only the read-only lookup CLI uses it."""
        s = self.settings
        k = min(k or s.default_k, s.max_k if k is None else max(k, 1))
        dense_rank: dict[str, int] = {}
        if mode == "hybrid":
            with self._lock:
                q = self.embedder.embed_query(query)
            scores = self.matrix @ q
            if part is not None:
                scores = np.where(np.array([p == part for p in self._part_of]), scores, -np.inf)
            dense = [i for i in np.argsort(-scores)[: s.dense_top_n] if np.isfinite(scores[i])]
            dense_rank = {self.ids[i]: r for r, i in enumerate(dense)}
        bm25_rank: dict[str, int] = {}
        if fts := _fts_query(query):
            if part is None:
                rows = self.q("SELECT id FROM rules_fts WHERE rules_fts MATCH ? ORDER BY bm25(rules_fts) LIMIT ?",
                              (fts, s.bm25_top_n))
            else:
                rows = self.q("SELECT id FROM rules_fts WHERE rules_fts MATCH ? AND id LIKE ? "
                              "ORDER BY bm25(rules_fts) LIMIT ?", (fts, part + " %", s.bm25_top_n))
            bm25_rank = {r[0]: i for i, r in enumerate(rows)}
        fused: dict[str, float] = {}
        for ranks in (dense_rank, bm25_rank):
            for rid, r in ranks.items():
                fused[rid] = fused.get(rid, 0.0) + 1.0 / (s.rrf_k + r + 1)
        exact = [i for i in dict.fromkeys(extract_rule_ids(query)) if i in self.rule_set
                 and (part is None or i.split(" ")[0] == part)]
        ordered = exact + [i for i, _ in sorted(fused.items(), key=lambda kv: -kv[1]) if i not in exact]
        return [
            Hit(i, fused.get(i, 0.0), dense_rank.get(i), bm25_rank.get(i), i in exact) for i in ordered[:k]
        ]

    def ranking(self, query: str, depth: int = 20) -> list[str]:
        """The ids of the standalone top-``depth`` for the raw question (identical for every setup, independent of any gold)."""
        return [h.id for h in self.search(query, depth)]

    def recall_at(self, query: str, gold: list[str], ks: tuple[int, ...] = (5, 10, 20)) -> dict[int, float]:
        """Standalone retriever recall@k on the raw question (identical for every setup)."""
        return recall_from_ranking(self.ranking(query, max(ks)), gold, ks)
