"""Dense (BAAI/bge-base-en-v1.5) and sparse (BM25) embedding wrappers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class SparseVector:
    """Sparse lexical vector representation compatible with Qdrant."""

    indices: list[int]
    values: list[float]


class DenseEmbedder(Protocol):
    """Protocol for dense text embedding models."""

    @property
    def dimension(self) -> int: ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, query: str) -> list[float]: ...


class SparseEmbedder(Protocol):
    """Protocol for sparse lexical embedding models (BM25 / SPLADE)."""

    def embed_documents(self, texts: list[str]) -> list[SparseVector]: ...

    def embed_query(self, query: str) -> SparseVector: ...


class FastEmbedDenseEmbedder:
    """Dense embedder backed by FastEmbed (default: BAAI/bge-base-en-v1.5)."""

    def __init__(self, model_name: str = "BAAI/bge-base-en-v1.5", dimension: int = 768) -> None:
        self.model_name = model_name
        self._dimension = dimension
        self._model = None

    def _get_model(self):
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=self.model_name)
        return self._model

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_model()
        return [vec.tolist() for vec in model.embed(texts)]

    def embed_query(self, query: str) -> list[float]:
        model = self._get_model()
        return next(iter(model.query_embed(query))).tolist()


class FastEmbedSparseEmbedder:
    """Sparse lexical embedder backed by FastEmbed BM25 (Qdrant/bm25)."""

    def __init__(self, model_name: str = "Qdrant/bm25") -> None:
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            from fastembed import SparseTextEmbedding

            self._model = SparseTextEmbedding(model_name=self.model_name)
        return self._model

    def embed_documents(self, texts: list[str]) -> list[SparseVector]:
        if not texts:
            return []
        model = self._get_model()
        return [
            SparseVector(indices=vec.indices.tolist(), values=vec.values.tolist())
            for vec in model.embed(texts)
        ]

    def embed_query(self, query: str) -> SparseVector:
        model = self._get_model()
        vec = next(iter(model.query_embed(query)))
        return SparseVector(indices=vec.indices.tolist(), values=vec.values.tolist())
