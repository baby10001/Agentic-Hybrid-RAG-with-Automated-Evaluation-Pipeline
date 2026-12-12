"""Enterprise SQLAlchemy tools for Billing and Tech Support worker agents."""

from __future__ import annotations

import re

from sqlalchemy import func, select
from sqlalchemy.orm import sessionmaker

from src.db.models import Invoice, SupportTicket

_TROUBLESHOOTING_KB = [
    {
        "id": "KB-001",
        "title": "SSO SAML 401 / Assertion Timeout",
        "keywords": {"sso", "saml", "401", "login", "idp", "auth", "timeout"},
        "resolution": "Verify IdP clock skew is within 60s and ensure AssertionConsumerService URL matches HTTPS.",
    },
    {
        "id": "KB-002",
        "title": "API 429 Rate Limit Exceeded",
        "keywords": {"429", "rate", "limit", "throttle", "quota", "api"},
        "resolution": "Implement exponential backoff with jitter and upgrade tier quota if sustained > 1200 req/min.",
    },
    {
        "id": "KB-003",
        "title": "Webhook Delivery Failures & Retries",
        "keywords": {"webhook", "500", "timeout", "delivery", "retry", "signature"},
        "resolution": "Ensure endpoint responds with HTTP 2xx within 5 seconds and validates X-Signature-256.",
    },
]


def lookup_customer_invoices(session_factory: sessionmaker, customer_id: int) -> list[dict]:
    """Read-only SQL lookup of invoices for a customer."""
    with session_factory() as session:
        rows = session.scalars(
            select(Invoice)
            .where(Invoice.customer_id == customer_id)
            .order_by(Invoice.id.asc())
        ).all()
        return [
            {
                "invoice_number": inv.invoice_number,
                "amount_usd": inv.amount_usd,
                "status": inv.status,
                "refunded_amount_usd": inv.refunded_amount_usd,
            }
            for inv in rows
        ]


def execute_refund(
    session_factory: sessionmaker,
    invoice_number: str,
    amount_usd: float,
) -> dict:
    """Persist an approved refund on the target invoice."""
    with session_factory() as session:
        inv = session.scalar(select(Invoice).where(Invoice.invoice_number == invoice_number))
        if inv is None:
            return {"ok": False, "error": f"Invoice {invoice_number} not found."}
        if amount_usd > inv.amount_usd:
            return {
                "ok": False,
                "error": f"Requested refund ${amount_usd:.2f} exceeds invoice amount ${inv.amount_usd:.2f}.",
            }
        inv.status = "refunded"
        inv.refunded_amount_usd = amount_usd
        session.commit()
        return {
            "ok": True,
            "invoice_number": inv.invoice_number,
            "refunded_amount_usd": amount_usd,
            "status": inv.status,
        }


def search_knowledge_base(query: str) -> list[dict]:
    """Search the troubleshooting knowledge base by keyword overlap."""
    tokens = set(re.findall(r"[a-z0-9]{2,}", query.lower()))
    scored: list[tuple[int, dict]] = []
    for article in _TROUBLESHOOTING_KB:
        overlap = len(tokens & article["keywords"])
        if overlap > 0:
            scored.append((overlap, article))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in scored[:2]]


def create_support_ticket(
    session_factory: sessionmaker,
    customer_id: int,
    title: str,
    description: str,
    priority: str = "medium",
) -> dict:
    """Create a Jira-style support ticket in the database."""
    with session_factory() as session:
        count = session.scalar(select(func.count(SupportTicket.id))) or 0
        ticket_key = f"SUP-{101 + int(count)}"
        ticket = SupportTicket(
            ticket_key=ticket_key,
            customer_id=customer_id,
            title=title[:190],
            description=description,
            priority=priority,
            status="open",
        )
        session.add(ticket)
        session.commit()
        return {
            "ticket_key": ticket.ticket_key,
            "title": ticket.title,
            "priority": ticket.priority,
            "status": ticket.status,
        }
