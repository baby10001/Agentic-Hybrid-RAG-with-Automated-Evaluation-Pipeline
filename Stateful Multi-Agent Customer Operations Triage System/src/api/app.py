"""FastAPI app exposing /chat, /threads/{id}/approve, /approve/{id}, and /metrics."""

from __future__ import annotations

import os

from fastapi import FastAPI

from src.agents.graph import CustomerOpsGraph
from src.api.schemas import ApprovalRequest, ChatRequest, ChatResponse
from src.db.models import create_session_factory
from src.db.seed import seed_database
from src.guardrails.pii import PIIGuardrail
from src.telemetry.otel import TelemetryManager


def create_app(
    database_url: str | None = None,
    trace_log_path: str | None = None,
    refund_threshold: float = 50.0,
) -> FastAPI:
    """Create and wire the FastAPI application."""
    db_url = database_url or os.getenv("DATABASE_URL", "sqlite:///./data/cust_ops.db")
    trace_path = trace_log_path or os.getenv("TRACE_LOG_PATH", "logs/traces.jsonl")

    session_factory = create_session_factory(db_url)
    seed_database(session_factory)

    guardrail = PIIGuardrail(use_presidio=True)
    telemetry = TelemetryManager(trace_log_path=trace_path)
    graph = CustomerOpsGraph(
        session_factory=session_factory,
        guardrail=guardrail,
        telemetry=telemetry,
        refund_approval_threshold=refund_threshold,
        openai_api_key=os.getenv("OPENAI_API_KEY", ""),
        llm_model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
        openai_base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
    )

    application = FastAPI(
        title="Customer Operations Triage System",
        version="0.1.0",
        description="Stateful Multi-Agent Customer Operations with PII Guardrails, HITL, and OpenTelemetry.",
    )
    application.state.graph = graph
    application.state.telemetry = telemetry
    application.state.session_factory = session_factory

    @application.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @application.post("/chat", response_model=ChatResponse)
    def chat(request: ChatRequest) -> ChatResponse:
        outcome = application.state.graph.run_turn(
            thread_id=request.thread_id,
            message=request.message,
            customer_id=request.customer_id,
            authorized_pii_rehydration=request.authorized_pii_rehydration,
        )
        return ChatResponse(
            thread_id=outcome.thread_id,
            status=outcome.status,
            reply=outcome.reply,
            route=outcome.route,
            pending_approval=outcome.pending_approval,
            pii_entities_masked=outcome.pii_entities_masked,
            trace_id=outcome.trace_id,
        )

    @application.post("/threads/{thread_id}/approve", response_model=ChatResponse)
    @application.post("/approve/{thread_id}", response_model=ChatResponse)
    def approve(thread_id: str, request: ApprovalRequest) -> ChatResponse:
        outcome = application.state.graph.resume_approval(
            thread_id=thread_id,
            approved=request.approved,
            reviewer=request.reviewer,
            authorized_pii_rehydration=request.authorized_pii_rehydration,
        )
        return ChatResponse(
            thread_id=outcome.thread_id,
            status=outcome.status,
            reply=outcome.reply,
            route=outcome.route,
            pending_approval=outcome.pending_approval,
            pii_entities_masked=outcome.pii_entities_masked,
            trace_id=outcome.trace_id,
        )

    @application.get("/metrics")
    def metrics() -> dict:
        return application.state.telemetry.metrics.snapshot()

    return application


app = create_app()
