"""Shared domain models for parsed elements, parent-child blocks, and synthesis."""

from typing import Literal

from pydantic import BaseModel, Field

ElementType = Literal["text", "table", "figure"]


class ParsedElement(BaseModel):
    """A structured element extracted from a PDF page."""

    element_id: str
    element_type: ElementType
    source_file: str
    page_number: int
    content: str = Field(..., description="Narrative text, Markdown table, or figure caption/description.")
    raw_image_path: str | None = Field(
        default=None,
        description="Filesystem path to cropped chart/figure PNG if element_type == 'figure'.",
    )
    surrounding_context: str = Field(
        default="",
        description="Adjacent narrative context on the same page.",
    )
    bbox: tuple[float, float, float, float] | None = None


class ParentBlock(BaseModel):
    """Full unfragmented parent block stored for generator context."""

    parent_id: str
    element_type: ElementType
    source_file: str
    page_number: int
    content: str
    raw_image_path: str | None = None


class ChildChunk(BaseModel):
    """Small high-precision child chunk indexed in pgvector."""

    chunk_id: str
    parent_id: str
    element_type: ElementType
    source_file: str
    page_number: int
    text: str


class RetrievedParent(BaseModel):
    """Parent block resolved from hybrid child retrieval."""

    parent: ParentBlock
    score: float = 0.0
    matched_children: list[str] = Field(default_factory=list)


class SynthesisResult(BaseModel):
    """Final multimodal RAG response with rendered tables and source figures."""

    answer: str
    tables: list[ParentBlock] = Field(default_factory=list)
    figures: list[ParentBlock] = Field(default_factory=list)
    sources: list[RetrievedParent] = Field(default_factory=list)
    latency_ms: float = 0.0
