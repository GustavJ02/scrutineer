"""Embedders. ``E5Embedder`` (the real one) applies the e5 prefixes: ``query: `` for queries and
``passage: `` for indexed rules (Apex did the same). ``HashEmbedder`` is a dependency-free stand-in for tests."""

from __future__ import annotations

import hashlib
import re
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from .settings import RetrievalSettings

Matrix = npt.NDArray[np.float32]


class Embedder(Protocol):
    def embed_passages(self, texts: list[str]) -> Matrix: ...
    def embed_query(self, text: str) -> npt.NDArray[np.float32]: ...


class E5Embedder:
    def __init__(self, settings: RetrievalSettings) -> None:
        from sentence_transformers import SentenceTransformer  # optional extra: pip install -e ".[embed]"

        self.settings = settings
        self.model: Any = SentenceTransformer(
            settings.embedding_model, revision=settings.embedding_revision, device=settings.device
        )
        self.model.max_seq_length = settings.max_seq_length

    def count_tokens(self, text: str) -> int:
        return len(self.model.tokenizer.encode(text, add_special_tokens=True))

    def embed_passages(self, texts: list[str]) -> Matrix:
        prefixed = [self.settings.passage_prefix + t for t in texts]
        out = self.model.encode(prefixed, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(out, dtype=np.float32)

    def embed_query(self, text: str) -> npt.NDArray[np.float32]:
        out = self.model.encode([self.settings.query_prefix + text], normalize_embeddings=True)
        return np.asarray(out[0], dtype=np.float32)

    def versions(self) -> dict[str, str]:
        import sentence_transformers
        import torch

        return {"sentence_transformers": sentence_transformers.__version__, "torch": torch.__version__}


class NullEmbedder:
    """Placeholder for code paths that never embed (lookups by id, BM25-only search)."""

    def embed_passages(self, texts: list[str]) -> Matrix:
        raise RuntimeError("NullEmbedder cannot embed")

    def embed_query(self, text: str) -> npt.NDArray[np.float32]:
        raise RuntimeError("NullEmbedder cannot embed")


class HashEmbedder:
    """Deterministic bag-of-words hashing embedder (tests only)."""

    dim = 64

    def _vec(self, text: str) -> npt.NDArray[np.float32]:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim] += 1.0
        n = float(np.linalg.norm(v))
        return v / n if n else v

    def embed_passages(self, texts: list[str]) -> Matrix:
        return np.stack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)

    def embed_query(self, text: str) -> npt.NDArray[np.float32]:
        return self._vec(text)
