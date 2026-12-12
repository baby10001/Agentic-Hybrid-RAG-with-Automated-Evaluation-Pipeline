# Stateful Multi-Agent Customer Operations Triage System

A stateful **Multi-Agent Customer Operations Triage System** featuring a **LangGraph Supervisor**, specialized **Billing** and **Tech Support** worker agents, **PII redaction guardrails**, **Human-in-the-Loop (HITL)** approval interrupts for high-value refunds, **SQLAlchemy** enterprise persistence, and **OpenTelemetry** observability.

---

## Architecture

```mermaid
flowchart TD
    USER[Customer Message] --> PII[PII Guardrail<br/>Mask Email, Card, SSN]
    PII --> SUP{LangGraph Supervisor<br/>Intent Router}

    SUP -->|billing| BILL[Billing Agent<br/>Read-Only Invoice SQL]
    SUP -->|tech_support| TECH[Tech Support Agent<br/>KB Search + Jira Ticket]
    SUP -->|general| GEN[General Assistant]

    BILL -->|Refund <= $50| EXEC[Execute Refund]
    BILL -->|Refund > $50| HITL[HITL Gate<br/>LangGraph interrupt]
    HITL -->|POST /threads/id/approve| EXEC
    HITL -->|Rejected| REJ[Cancel Refund]

    EXEC --> REHYD[Authorized PII Re-Hydration]
    TECH --> REHYD
    GEN --> REHYD
    REJ --> REHYD

    REHYD --> OTEL[OpenTelemetry JSONL + /metrics]
```

---

## Project Structure

```text
├── src/
│   ├── agents/
│   │   ├── graph.py         # LangGraph Supervisor, workers & HITL interrupt()
│   │   └── tools.py         # Invoice SQL, refund execution, KB search & tickets
│   ├── api/
│   │   ├── app.py           # FastAPI /health, /chat, /threads/{id}/approve, /metrics
│   │   └── schemas.py       # Pydantic request/response models
│   ├── db/
│   │   ├── models.py        # SQLAlchemy Customers, Orders, Invoices, SupportTickets
│   │   └── seed.py          # Realistic enterprise seed data
│   ├── guardrails/
│   │   └── pii.py           # Presidio + regex/Luhn PII masking & re-hydration
│   └── telemetry/
│       └── otel.py          # OpenTelemetry TracerProvider, JSONL exporter & metrics
├── tests/                   # Integration tests (PII, routing, HITL, telemetry)
└── pyproject.toml
```

---

## Quickstart

```powershell
uv venv
uv pip install -e ".[dev]"
uvicorn src.api.app:app --reload
```

### Run Tests & Linter

```powershell
pytest -v
ruff check src tests
```
