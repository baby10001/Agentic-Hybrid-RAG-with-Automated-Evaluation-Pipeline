"""Unit tests for strict citation parsing and refusal guardrails."""

from src.agent.citations import (
    REFUSAL_MESSAGE,
    enforce_citations,
    extract_citation_ids,
)
from src.models import DocumentChunk, RetrievedChunk


def _context(chunk_id: str, rerank_score: float = 0.85) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=DocumentChunk(
            chunk_id=chunk_id,
            text="Qdrant stores 768-dimensional dense vectors and BM25 sparse vectors.",
            source_file="architecture.md",
            page_number=None,
            section_header="Indexing",
        ),
        hybrid_score=0.75,
        rerank_score=rerank_score,
    )


def test_extract_citation_ids_preserves_order_and_deduplicates() -> None:
    text = "Fact A [arch_p0_001_abc123]. Fact B [ops_p1_002_def456] and again [arch_p0_001_abc123]."
    assert extract_citation_ids(text) == ["arch_p0_001_abc123", "ops_p1_002_def456"]


def test_enforce_citations_accepts_valid_and_strips_hallucinated() -> None:
    ctx = [_context("arch_p0_001_abc123")]
    raw = "Qdrant uses 768-dim vectors [arch_p0_001_abc123] and magic [fake_999_ffffff]."
    res = enforce_citations(raw, ctx, min_rerank_score=0.15)

    assert not res.refused
    assert res.valid_citation_ids == ["arch_p0_001_abc123"]
    assert res.invalid_citation_ids == ["fake_999_ffffff"]
    assert "[fake_999_ffffff]" not in res.answer
    assert "[arch_p0_001_abc123]" in res.answer
    assert len(res.citations) == 1
    assert res.citations[0].source_file == "architecture.md"


def test_enforce_citations_refuses_when_no_valid_citations_present() -> None:
    ctx = [_context("arch_p0_001_abc123")]
    raw = "Qdrant uses 768-dim vectors without any citation."
    res = enforce_citations(raw, ctx, min_rerank_score=0.15)

    assert res.refused
    assert res.answer == REFUSAL_MESSAGE
    assert res.citations == []


def test_enforce_citations_refuses_when_context_below_threshold() -> None:
    ctx = [_context("arch_p0_001_abc123", rerank_score=0.05)]
    raw = "Some answer [arch_p0_001_abc123]."
    res = enforce_citations(raw, ctx, min_rerank_score=0.15)

    assert res.refused
    assert res.answer == REFUSAL_MESSAGE
    assert res.citations == []


def test_enforce_citations_refuses_when_context_empty() -> None:
    res = enforce_citations("Any answer [chk_1].", [], min_rerank_score=0.15)
    assert res.refused
    assert res.answer == REFUSAL_MESSAGE
