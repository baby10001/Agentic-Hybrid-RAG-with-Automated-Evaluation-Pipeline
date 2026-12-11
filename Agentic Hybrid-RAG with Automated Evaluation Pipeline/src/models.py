"""Shared domain models for chunks, retrieval results, citations, and latency."""

from typing import Literal

from pydantic import BaseModel, Field

RouteType = Literal["vector_search", "direct_answer", "out_of_scope"]


class DocumentChunk(BaseModel):
    """A semantically chunked piece of a PDF or Markdown document."""

    chunk_id: str = Field(..., description="Deterministic unique chunk identifier.")
    text: str = Field(..., description="Chunk text content.")
    source_file: str = Field(..., description="Source file name or relative path.")
    page_number: int | None = Field(
        default=None,
        description="1-indexed page number for PDFs, or None for non-paginated formats.",
    )
    section_header: str | None = Field(
        default=None,
        description="Nearest preceding section or heading title.",
    )


class RetrievedChunk(BaseModel):
    """A retrieved (and optionally reranked) chunk with relevance scores."""

    chunk: DocumentChunk
    hybrid_score: float = 0.0
    rerank_score: float | None = None


class Citation(BaseModel):
    """Verified citation linking an inline [chunk_id] to source metadata."""

    chunk_id: str
    source_file: str
    page_number: int | None = None
    section_header: str | None = None
    excerpt: str = ""
    rerank_score: float | None = None


class LatencyBreakdown(BaseModel):
    """Per-stage latency measurements in milliseconds."""

    routing_ms: float = 0.0
    rewriting_ms: float = 0.0
    retrieval_ms: float = 0.0
    reranking_ms: float = 0.0
    generation_ms: float = 0.0
    total_ms: float = 0.0
