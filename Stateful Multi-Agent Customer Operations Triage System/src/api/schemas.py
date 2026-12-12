"""Pydantic request and response schemas for /chat, /approve, and /metrics."""

from typing import Literal

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """Customer message payload."""

    thread_id: str = Field(default="default-thread", min_length=1)
    customer_id: int = Field(default=1, ge=1)
    message: str = Field(..., min_length=1)
    authorized_pii_rehydration: bool = False


class ChatResponse(BaseModel):
    """Response from /chat or /approve."""

    thread_id: str
    status: Literal["completed", "interrupted"]
    reply: str
    route: str
    pending_approval: dict | None = None
    pii_entities_masked: dict[str, int] = Field(default_factory=dict)
    trace_id: str = ""


class ApprovalRequest(BaseModel):
    """Human-in-the-loop approval decision."""

    approved: bool
    reviewer: str = "ops-supervisor"
    authorized_pii_rehydration: bool = False
