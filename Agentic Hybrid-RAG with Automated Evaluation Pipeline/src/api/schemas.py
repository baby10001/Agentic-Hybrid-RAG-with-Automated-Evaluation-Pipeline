"""Pydantic schemas for FastAPI /ingest and /query endpoints."""

from pydantic import BaseModel, Field

from src.models import Citation, LatencyBreakdown, RouteType


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = "ok"
    collection: str


class IngestResponse(BaseModel):
    """Response returned after ingesting PDF or Markdown documents."""

    files_processed: list[str]
    chunks_indexed: int
    collection_name: str
    latency_ms: float


class QueryRequest(BaseModel):
    """Query request payload."""

    query: str = Field(..., min_length=1, description="User question or message.")
    stream: bool = Field(
        default=False,
        description="If true, stream response as Server-Sent Events (SSE).",
    )


class QueryResponse(BaseModel):
    """Structured JSON response for /query."""

    answer: str
    route: RouteType
    rewritten_queries: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    refused: bool = False
    latency_ms: LatencyBreakdown
