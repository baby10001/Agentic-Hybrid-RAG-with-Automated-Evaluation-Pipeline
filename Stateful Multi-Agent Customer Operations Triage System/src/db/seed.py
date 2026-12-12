"""Idempotent database seeder with realistic customers, orders, invoices, and tickets."""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from src.db.models import Customer, Invoice, Order, SupportTicket


def seed_database(session_factory: sessionmaker) -> None:
    """Populate the database with sample enterprise records if empty."""
    with session_factory() as session:
        existing = session.scalar(select(Customer.id).limit(1))
        if existing is not None:
            return

        c1 = Customer(name="Alice Johnson", email="alice.johnson@acme.io", tier="enterprise")
        c2 = Customer(name="Bob Martinez", email="bob.martinez@globex.com", tier="pro")
        c3 = Customer(name="Carol Chen", email="carol.chen@initech.org", tier="standard")
        session.add_all([c1, c2, c3])
        session.flush()

        o1 = Order(customer_id=c1.id, order_number="ORD-1001", product_name="Enterprise AI Seat Pack", status="completed")
        o2 = Order(customer_id=c2.id, order_number="ORD-1002", product_name="Pro API Add-on", status="completed")
        o3 = Order(customer_id=c3.id, order_number="ORD-1003", product_name="Starter Telemetry Pack", status="completed")
        session.add_all([o1, o2, o3])
        session.flush()

        inv1 = Invoice(customer_id=c1.id, order_id=o1.id, invoice_number="INV-2026-001", amount_usd=240.00, status="paid")
        inv2 = Invoice(customer_id=c2.id, order_id=o2.id, invoice_number="INV-2026-002", amount_usd=125.00, status="paid")
        inv3 = Invoice(customer_id=c3.id, order_id=o3.id, invoice_number="INV-2026-003", amount_usd=29.00, status="paid")
        session.add_all([inv1, inv2, inv3])

        t1 = SupportTicket(
            ticket_key="SUP-101",
            customer_id=c1.id,
            title="SSO SAML assertion timeout on EU region",
            description="Users intermittently see 401 after IdP redirect.",
            priority="high",
            status="in_progress",
        )
        session.add(t1)
        session.commit()
