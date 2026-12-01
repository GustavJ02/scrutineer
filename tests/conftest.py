from __future__ import annotations

from pathlib import Path

import pytest
from synthetic import SYNTHETIC

from scrutineer.retrieval.embeddings import HashEmbedder
from scrutineer.retrieval.index import RuleIndex, embed_rules
from scrutineer.retrieval.settings import RetrievalSettings
from scrutineer.rulebook.parser import parse_text
from scrutineer.rulebook.store import write_db

SETTINGS = RetrievalSettings(embedding_model="hash", embedding_revision="test")


@pytest.fixture()
def index(tmp_path: Path) -> RuleIndex:
    db = tmp_path / "rb.db"
    write_db(parse_text(SYNTHETIC), db, {"rulebook_version": "TEST", "pdf_sha256": "x"})
    emb = HashEmbedder()
    embed_rules(db, emb, SETTINGS, {})
    return RuleIndex(db, emb, SETTINGS)
