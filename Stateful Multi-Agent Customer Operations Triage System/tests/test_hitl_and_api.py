"""Integration tests for HITL interrupt/approve lifecycle, OpenTelemetry, and /metrics."""

import json
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy import select
from src.api.app import create_app
from src.db.models import Invoice


def test_hitl_interrupt_and_approve_lifecycle(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'hitl.db'}"
    trace_file = tmp_path / "traces.jsonl"
    app = create_app(database_url=db_url, trace_log_path=str(trace_file))
    client = TestClient(app)

    # Refund > $50 triggers LangGraph interrupt()
    resp = client.post(
        "/chat",
        json={
            "thread_id": "thread-refund-125",
            "customer_id": 2,
            "message": "Please issue a $125.00 refund for invoice INV-2026-002.",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "interrupted"
    assert data["route"] == "billing"
    assert data["pending_approval"]["amount_usd"] == 125.0
    assert data["pending_approval"]["invoice_number"] == "INV-2026-002"

    # Approve via /threads/{id}/approve
    approve_resp = client.post(
        "/threads/thread-refund-125/approve",
        json={"approved": True, "reviewer": "finance-lead"},
    )
    assert approve_resp.status_code == 200
    app_data = approve_resp.json()
    assert app_data["status"] == "completed"
    assert "approved by finance-lead" in app_data["reply"]

    # Verify DB state updated
    with app.state.session_factory() as session:
        inv = session.scalar(select(Invoice).where(Invoice.invoice_number == "INV-2026-002"))
        assert inv is not None
        assert inv.status == "refunded"
        assert inv.refunded_amount_usd == 125.0

    # Refund <= $50 auto-executes without HITL interrupt
    small_resp = client.post(
        "/chat",
        json={
            "thread_id": "thread-refund-29",
            "customer_id": 3,
            "message": "Please refund $29.00 for invoice INV-2026-003.",
        },
    )
    assert small_resp.status_code == 200
    assert small_resp.json()["status"] == "completed"
    assert "auto-policy" in small_resp.json()["reply"]

    # Verify /metrics and OpenTelemetry JSONL trace output
    metrics = client.get("/metrics").json()
    assert metrics["total_requests"] == 2
    assert metrics["hitl_interrupts"] == 1
    assert metrics["hitl_approved"] == 1

    assert trace_file.exists()
    trace_lines = [json.loads(ln) for ln in trace_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    span_names = {t["name"] for t in trace_lines}
    assert "triage.turn" in span_names
    assert "agent.supervisor" in span_names
    assert "agent.hitl_gate" in span_names


def test_hitl_rejection_does_not_refund_invoice(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'reject.db'}"
    trace_file = tmp_path / "traces.jsonl"
    app = create_app(database_url=db_url, trace_log_path=str(trace_file))
    client = TestClient(app)

    r1 = client.post(
        "/chat",
        json={
            "thread_id": "thread-reject-240",
            "customer_id": 1,
            "message": "Refund $240.00 on INV-2026-001.",
        },
    )
    assert r1.json()["status"] == "interrupted"

    r2 = client.post(
        "/approve/thread-reject-240",
        json={"approved": False, "reviewer": "risk-ops"},
    )
    assert r2.status_code == 200
    assert "rejected by risk-ops" in r2.json()["reply"]

    with app.state.session_factory() as session:
        inv = session.scalar(select(Invoice).where(Invoice.invoice_number == "INV-2026-001"))
        assert inv is not None
        assert inv.status == "paid"
        assert inv.refunded_amount_usd == 0.0
