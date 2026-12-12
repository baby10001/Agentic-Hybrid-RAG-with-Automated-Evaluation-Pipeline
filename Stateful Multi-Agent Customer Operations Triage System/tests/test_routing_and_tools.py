"""Integration tests for supervisor routing, invoice lookup, KB search, and ticket creation."""

from pathlib import Path

from fastapi.testclient import TestClient
from src.api.app import create_app


def _make_client(tmp_path: Path) -> TestClient:
    db_url = f"sqlite:///{tmp_path / 'test_ops.db'}"
    trace_path = str(tmp_path / "traces.jsonl")
    app = create_app(database_url=db_url, trace_log_path=trace_path)
    return TestClient(app)


def test_supervisor_routes_billing_tech_and_general(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    # 1. Billing (read-only invoice lookup)
    r1 = client.post(
        "/chat",
        json={"thread_id": "t-bill", "customer_id": 1, "message": "Show my recent invoices."},
    )
    assert r1.status_code == 200
    assert r1.json()["route"] == "billing"
    assert "INV-2026-001" in r1.json()["reply"]
    assert "$240.00" in r1.json()["reply"]

    # 2. Tech support (KB search + Jira-style ticket creation)
    r2 = client.post(
        "/chat",
        json={
            "thread_id": "t-tech",
            "customer_id": 1,
            "message": "We are getting SSO SAML 401 timeout errors on login.",
        },
    )
    assert r2.status_code == 200
    body2 = r2.json()
    assert body2["route"] == "tech_support"
    assert "SUP-" in body2["reply"]
    assert "KB-001" in body2["reply"]

    # 3. General
    r3 = client.post(
        "/chat",
        json={"thread_id": "t-gen", "customer_id": 1, "message": "Hello there!"},
    )
    assert r3.status_code == 200
    assert r3.json()["route"] == "general"
