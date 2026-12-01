from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class RetrievalSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    embedding_model: str
    embedding_revision: str
    query_prefix: str = "query: "
    passage_prefix: str = "passage: "
    device: str = "cpu"
    max_seq_length: int = 512
    dense_top_n: int = 50
    bm25_top_n: int = 50
    rrf_k: int = 60
    default_k: int = 5
    max_k: int = 10
    expand_abbreviations: bool = True  # append glossary expansions to indexed text (BM25 and dense)
