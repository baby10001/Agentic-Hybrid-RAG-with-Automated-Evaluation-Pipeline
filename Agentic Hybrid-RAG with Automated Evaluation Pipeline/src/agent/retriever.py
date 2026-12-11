"""Hybrid Qdrant retriever (dense + BM25 RRF) and cross-encoder reranker."""

from __future__ import annotations

from typing import Protocol

from qdrant_client import QdrantClient, models

from src.ingestion.embedder import DenseEmbedder, SparseEmbedder
from src.models import DocumentChunk, RetrievedChunk


class Reranker(Protocol):
    """Protocol for cross-encoder rerankers."""

    def score(self, query: str, documents: list[str]) -> list[float]: ...


class FastEmbedReranker:
    """Cross-encoder reranker backed by FastEmbed (default: BAAI/bge-reranker-base)."""

    def __init__(self, model_name: str = "BAAI/bge-reranker-base") -> None:
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            self._model = TextCrossEncoder(model_name=self.model_name)
        return self._model

    def score(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        model = self._get_model()
        return [float(s) for s in model.rerank(query, documents)]


class HybridRetriever:
    """Retrieves top-K hybrid candidates from Qdrant and reranks them with a cross-encoder."""

    def __init__(
        self,
        client: QdrantClient,
        collection_name: str,
        dense_embedder: DenseEmbedder,
        sparse_embedder: SparseEmbedder,
        reranker: Reranker | None = None,
    ) -> None:
        self.client = client
        self.collection_name = collection_name
        self.dense_embedder = dense_embedder
        self.sparse_embedder = sparse_embedder
        self.reranker = reranker

    def retrieve(self, query: str, top_k: int = 20) -> list[RetrievedChunk]:
        """Run hybrid (dense + sparse RRF) search for a single query."""
        if not self.client.collection_exists(self.collection_name):
            return []

        dense_vec = self.dense_embedder.embed_query(query)
        sparse_vec = self.sparse_embedder.embed_query(query)

        response = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=[
                models.Prefetch(
                    query=dense_vec,
                    using="dense",
                    limit=top_k,
                ),
                models.Prefetch(
                    query=models.SparseVector(
                        indices=sparse_vec.indices,
                        values=sparse_vec.values,
                    ),
                    using="sparse",
                    limit=top_k,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=top_k,
            with_payload=True,
        )

        results: list[RetrievedChunk] = []
        for point in response.points:
            payload = point.payload or {}
            chunk = DocumentChunk(
                chunk_id=str(payload.get("chunk_id", point.id)),
                text=str(payload.get("text", "")),
                source_file=str(payload.get("source_file", "unknown")),
                page_number=payload.get("page_number"),
                section_header=payload.get("section_header"),
            )
            results.append(
                RetrievedChunk(
                    chunk=chunk,
                    hybrid_score=float(point.score or 0.0),
                )
            )
        return results

    def retrieve_multi(self, queries: list[str], top_k: int = 20) -> list[RetrievedChunk]:
        """Retrieve hybrid results across rewritten sub-queries, deduplicating by chunk_id."""
        by_id: dict[str, RetrievedChunk] = {}
        for q in queries:
            for item in self.retrieve(q, top_k=top_k):
                cid = item.chunk.chunk_id
                existing = by_id.get(cid)
                if existing is None or item.hybrid_score > existing.hybrid_score:
                    by_id[cid] = item

        merged = sorted(by_id.values(), key=lambda r: r.hybrid_score, reverse=True)
        return merged[:top_k]

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Rerank candidate chunks using the cross-encoder and return top_k."""
        if not candidates:
            return []
        if self.reranker is None:
            return candidates[:top_k]

        docs = [c.chunk.text for c in candidates]
        scores = self.reranker.score(query, docs)
        if len(scores) != len(candidates):
            raise ValueError(
                f"Reranker returned {len(scores)} scores for {len(candidates)} candidates"
            )

        reranked = [
            RetrievedChunk(
                chunk=cand.chunk,
                hybrid_score=cand.hybrid_score,
                rerank_score=float(score),
            )
            for cand, score in zip(candidates, scores, strict=True)
        ]
        reranked.sort(key=lambda r: r.rerank_score or 0.0, reverse=True)
        return reranked[:top_k]
