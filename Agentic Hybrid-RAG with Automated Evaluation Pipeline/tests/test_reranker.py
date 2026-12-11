"""Unit tests for hybrid retrieval deduplication and cross-encoder reranking."""

from unittest.mock import MagicMock

import pytest
from src.agent.retriever import HybridRetriever
from src.ingestion.embedder import SparseVector
from src.models import DocumentChunk, RetrievedChunk


class _FakeDense:
    dimension = 4

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2, 0.3, 0.4] for _ in texts]

    def embed_query(self, query: str) -> list[float]:
        return [0.1, 0.2, 0.3, 0.4]


class _FakeSparse:
    def embed_documents(self, texts: list[str]) -> list[SparseVector]:
        return [SparseVector(indices=[1], values=[1.0]) for _ in texts]

    def embed_query(self, query: str) -> SparseVector:
        return SparseVector(indices=[1], values=[1.0])


class _FakeReranker:
    def __init__(self, scores: list[float]) -> None:
        self._scores = scores

    def score(self, query: str, documents: list[str]) -> list[float]:
        return self._scores


def _make_candidates(n: int) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk=DocumentChunk(
                chunk_id=f"chk_{i:02d}",
                text=f"Document chunk number {i}",
                source_file="doc.md",
                page_number=1,
                section_header="Sec",
            ),
            hybrid_score=0.5,
        )
        for i in range(n)
    ]


def test_rerank_orders_descending_and_truncates_to_top_5() -> None:
    candidates = _make_candidates(10)
    scores = [0.1, 0.9, 0.2, 0.85, 0.05, 0.7, 0.3, 0.95, 0.4, 0.6]
    retriever = HybridRetriever(
        client=MagicMock(),
        collection_name="test_col",
        dense_embedder=_FakeDense(),
        sparse_embedder=_FakeSparse(),
        reranker=_FakeReranker(scores),
    )

    top5 = retriever.rerank("test query", candidates, top_k=5)
    assert len(top5) == 5
    assert [c.chunk.chunk_id for c in top5] == ["chk_07", "chk_01", "chk_03", "chk_05", "chk_09"]
    assert [c.rerank_score for c in top5] == [0.95, 0.9, 0.85, 0.7, 0.6]


def test_rerank_raises_on_mismatched_score_length() -> None:
    candidates = _make_candidates(3)
    retriever = HybridRetriever(
        client=MagicMock(),
        collection_name="test_col",
        dense_embedder=_FakeDense(),
        sparse_embedder=_FakeSparse(),
        reranker=_FakeReranker([0.5, 0.4]),
    )
    with pytest.raises(ValueError):
        retriever.rerank("query", candidates, top_k=5)


def test_retrieve_multi_deduplicates_by_chunk_id() -> None:
    retriever = HybridRetriever(
        client=MagicMock(),
        collection_name="test_col",
        dense_embedder=_FakeDense(),
        sparse_embedder=_FakeSparse(),
    )
    c1 = _make_candidates(1)[0]
    c1_higher = RetrievedChunk(chunk=c1.chunk, hybrid_score=0.92)
    c2 = _make_candidates(2)[1]

    retriever.retrieve = MagicMock(side_effect=[[c1, c2], [c1_higher]])
    merged = retriever.retrieve_multi(["sub1", "sub2"], top_k=20)

    assert len(merged) == 2
    assert merged[0].chunk.chunk_id == c1.chunk.chunk_id
    assert merged[0].hybrid_score == 0.92
