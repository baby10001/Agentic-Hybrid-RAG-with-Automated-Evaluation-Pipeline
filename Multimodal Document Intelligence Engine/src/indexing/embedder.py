"""Dense embedding protocol and FastEmbed implementation."""

from __future__ import annotations

from typing import Protocol


class Embedder(Protocol):
    """Protocol for dense text embedders."""

    @property
    def dimension(self) -> int: ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, query: str) -> list[float]: ...


class FastEmbedder:
    """FastEmbed wrapper (default: BAAI/bge-base-en-v1.5)."""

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
        return [v.tolist() for v in model.embed(texts)]

    def embed_query(self, query: str) -> list[float]:
        model = self._get_model()
        return next(iter(model.query_embed(query))).tolist()
