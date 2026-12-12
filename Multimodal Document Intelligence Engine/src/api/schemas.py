"""Pydantic schemas for /health, /ingest, and /query endpoints."""

from pydantic import BaseModel, Field

from src.models import ParentBlock, RetrievedParent


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = "ok"


class IngestResponse(BaseModel):
    """Summary returned after ingesting a PDF."""

    source_file: str
    elements_extracted: int
    tables_extracted: int
    figures_extracted: int
    parents_indexed: int
    children_indexed: int
    latency_ms: float


class QueryRequest(BaseModel):
    """Query payload."""

    question: str = Field(..., min_length=1, description="Question across text, tables, and charts.")


class FigureResult(BaseModel):
    """Figure metadata with HTTP URL for UI rendering."""

    parent_id: str
    source_file: str
    page_number: int
    description: str
    image_url: str | None = None


class QueryResponse(BaseModel):
    """Structured multimodal answer with rendered tables and source figures."""

    answer: str
    tables: list[ParentBlock] = Field(default_factory=list)
    figures: list[FigureResult] = Field(default_factory=list)
    sources: list[RetrievedParent] = Field(default_factory=list)
    latency_ms: float
