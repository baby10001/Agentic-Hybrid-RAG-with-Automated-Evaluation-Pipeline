"""LangGraph Supervisor + Billing/Tech Support workers with HITL interrupt() and OpenTelemetry."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Literal, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel
from sqlalchemy.orm import sessionmaker

from src.agents.tools import (
    create_support_ticket,
    execute_refund,
    lookup_customer_invoices,
    search_knowledge_base,
)
from src.guardrails.pii import PIIGuardrail
from src.telemetry.otel import TelemetryManager

RouteIntent = Literal["billing", "tech_support", "general"]

_BILLING_RE = re.compile(r"\b(refunds?|invoices?|billing|charges?|payments?|usd|\$\d+)\b", re.IGNORECASE)
_TECH_RE = re.compile(
    r"\b(error|bug|401|429|500|sso|saml|webhook|api|timeout|crash|ticket|broken|login)\b",
    re.IGNORECASE,
)
_AMOUNT_RE = re.compile(r"\$\s*(\d+(?:\.\d{1,2})?)")
_INVOICE_RE = re.compile(r"\b(INV-\d{4}-\d{3})\b", re.IGNORECASE)


class RouteDecision(BaseModel):
    """Structured supervisor routing output."""

    route: RouteIntent


class TriageState(TypedDict, total=False):
    """Conversation state persisted by LangGraph checkpointer."""

    customer_id: int
    user_message: str
    route: RouteIntent
    invoices: list[dict]
    pending_tool_call: dict | None
    approval_decision: dict | None
    kb_hits: list[dict]
    created_ticket: dict | None
    reply: str
    tool_calls_executed: list[str]


@dataclass
class TriageOutcome:
    """Result of a single /chat or /approve turn."""

    thread_id: str
    status: Literal["completed", "interrupted"]
    reply: str
    route: str = "general"
    pending_approval: dict | None = None
    pii_entities_masked: dict[str, int] = field(default_factory=dict)
    trace_id: str = ""


class CustomerOpsGraph:
    """Stateful multi-agent LangGraph workflow with PII guardrails, HITL, and OpenTelemetry."""

    def __init__(
        self,
        session_factory: sessionmaker,
        guardrail: PIIGuardrail,
        telemetry: TelemetryManager,
        refund_approval_threshold: float = 50.0,
        openai_api_key: str = "",
        llm_model: str = "gpt-4o-mini",
        openai_base_url: str = "https://api.openai.com/v1",
    ) -> None:
        self.session_factory = session_factory
        self.guardrail = guardrail
        self.telemetry = telemetry
        self.refund_approval_threshold = refund_approval_threshold
        self._llm = None
        if openai_api_key:
            from langchain_openai import ChatOpenAI

            self._llm = ChatOpenAI(
                api_key=openai_api_key,
                model=llm_model,
                base_url=openai_base_url,
                temperature=0.0,
            )
        self._vaults: dict[str, dict[str, str]] = {}
        self._checkpointer = MemorySaver()
        self._graph = self._build_graph()

    def _build_graph(self):
        builder = StateGraph(TriageState)
        builder.add_node("supervisor", self._supervisor_node)
        builder.add_node("billing_agent", self._billing_node)
        builder.add_node("hitl_gate", self._hitl_gate_node)
        builder.add_node("tech_support_agent", self._tech_support_node)
        builder.add_node("general_agent", self._general_node)

        builder.set_entry_point("supervisor")
        builder.add_conditional_edges(
            "supervisor",
            lambda s: s["route"],
            {
                "billing": "billing_agent",
                "tech_support": "tech_support_agent",
                "general": "general_agent",
            },
        )
        builder.add_conditional_edges(
            "billing_agent",
            lambda s: "hitl" if s.get("pending_tool_call") else "done",
            {
                "hitl": "hitl_gate",
                "done": END,
            },
        )
        builder.add_edge("hitl_gate", END)
        builder.add_edge("tech_support_agent", END)
        builder.add_edge("general_agent", END)

        return builder.compile(checkpointer=self._checkpointer)

    def _classify_intent(self, message: str) -> RouteIntent:
        if self._llm is not None:
            router = self._llm.with_structured_output(RouteDecision)
            res: RouteDecision = router.invoke(
                "Classify customer message into 'billing', 'tech_support', or 'general':\n"
                + message
            )
            return res.route

        if _BILLING_RE.search(message):
            return "billing"
        if _TECH_RE.search(message):
            return "tech_support"
        return "general"

    def _supervisor_node(self, state: TriageState) -> TriageState:
        with self.telemetry.tracer.start_as_current_span("agent.supervisor") as span:
            msg = state["user_message"]
            route = self._classify_intent(msg)
            prompt_tokens = max(1, len(msg.split()) * 2)
            completion_tokens = 8
            self.telemetry.metrics.record_tokens(prompt_tokens, completion_tokens)
            span.set_attribute("agent.route", route)
            span.set_attribute("llm.token_count.prompt", prompt_tokens)
            span.set_attribute("llm.token_count.completion", completion_tokens)
            return {"route": route, "tool_calls_executed": []}

    def _billing_node(self, state: TriageState) -> TriageState:
        with self.telemetry.tracer.start_as_current_span("agent.billing") as span:
            cid = state["customer_id"]
            msg = state["user_message"]
            invoices = lookup_customer_invoices(self.session_factory, cid)
            tools_used = [*state.get("tool_calls_executed", []), "lookup_customer_invoices"]
            span.set_attribute("billing.invoice_count", len(invoices))

            if "refund" in msg.lower():
                inv_match = _INVOICE_RE.search(msg)
                amt_match = _AMOUNT_RE.search(msg)
                target_inv = inv_match.group(1).upper() if inv_match else (
                    invoices[0]["invoice_number"] if invoices else "INV-UNKNOWN"
                )
                amount = float(amt_match.group(1)) if amt_match else (
                    float(invoices[0]["amount_usd"]) if invoices else 0.0
                )
                requires_approval = amount > self.refund_approval_threshold
                return {
                    "invoices": invoices,
                    "tool_calls_executed": tools_used,
                    "pending_tool_call": {
                        "tool": "issue_refund",
                        "invoice_number": target_inv,
                        "amount_usd": amount,
                        "requires_approval": requires_approval,
                        "reason": msg[:200],
                    },
                }

            if not invoices:
                reply = "No invoices were found for your account."
            else:
                inv_lines = [
                    f"{i['invoice_number']}: ${i['amount_usd']:.2f} ({i['status']})"
                    for i in invoices
                ]
                reply = "Here are your current invoices: " + "; ".join(inv_lines) + "."

            return {
                "invoices": invoices,
                "pending_tool_call": None,
                "tool_calls_executed": tools_used,
                "reply": reply,
            }

    def _hitl_gate_node(self, state: TriageState) -> TriageState:
        pending = state.get("pending_tool_call") or {}
        requires_approval = bool(pending.get("requires_approval", False))

        with self.telemetry.tracer.start_as_current_span("agent.hitl_gate") as span:
            span.set_attribute("hitl.requires_approval", requires_approval)
            span.set_attribute("hitl.amount_usd", float(pending.get("amount_usd", 0.0)))

            approved = True
            reviewer = "auto-policy"
            if requires_approval:
                decision = interrupt(
                    {
                        "action": pending.get("tool", "issue_refund"),
                        "invoice_number": pending.get("invoice_number"),
                        "amount_usd": pending.get("amount_usd"),
                        "reason": pending.get("reason", ""),
                    }
                )
                approved = bool(decision.get("approved", False))
                reviewer = str(decision.get("reviewer", "human-operator"))
                self.telemetry.metrics.record_approval(approved)

            if not approved:
                return {
                    "approval_decision": {"approved": False, "reviewer": reviewer},
                    "pending_tool_call": None,
                    "reply": (
                        f"Refund of ${pending.get('amount_usd', 0.0):.2f} for "
                        f"{pending.get('invoice_number')} was rejected by {reviewer}."
                    ),
                }

            res = execute_refund(
                self.session_factory,
                invoice_number=str(pending.get("invoice_number")),
                amount_usd=float(pending.get("amount_usd", 0.0)),
            )
            tools_used = [*state.get("tool_calls_executed", []), "issue_refund"]
            if res.get("ok"):
                reply = (
                    f"Refund of ${res['refunded_amount_usd']:.2f} for {res['invoice_number']} "
                    f"has been processed (approved by {reviewer})."
                )
            else:
                reply = f"Unable to process refund: {res.get('error', 'unknown error')}"

            return {
                "approval_decision": {"approved": True, "reviewer": reviewer},
                "pending_tool_call": None,
                "tool_calls_executed": tools_used,
                "reply": reply,
            }

    def _tech_support_node(self, state: TriageState) -> TriageState:
        with self.telemetry.tracer.start_as_current_span("agent.tech_support") as span:
            msg = state["user_message"]
            hits = search_knowledge_base(msg)
            ticket = create_support_ticket(
                self.session_factory,
                customer_id=state["customer_id"],
                title=msg[:120],
                description=msg,
                priority="high" if "401" in msg or "500" in msg else "medium",
            )
            span.set_attribute("support.kb_hits", len(hits))
            span.set_attribute("support.ticket_key", ticket["ticket_key"])

            kb_text = (
                f" KB Guidance ({hits[0]['id']}): {hits[0]['resolution']}"
                if hits
                else ""
            )
            reply = (
                f"Created support ticket {ticket['ticket_key']} "
                f"(priority={ticket['priority']}, status={ticket['status']}).{kb_text}"
            )
            return {
                "kb_hits": hits,
                "created_ticket": ticket,
                "tool_calls_executed": ["search_knowledge_base", "create_support_ticket"],
                "reply": reply,
            }

    def _general_node(self, state: TriageState) -> TriageState:
        with self.telemetry.tracer.start_as_current_span("agent.general"):
            return {
                "reply": (
                    "Hello! I am the Customer Operations Triage Assistant. "
                    "I can help with billing/invoices/refunds or technical support tickets."
                )
            }

    def run_turn(
        self,
        thread_id: str,
        message: str,
        customer_id: int = 1,
        authorized_pii_rehydration: bool = False,
    ) -> TriageOutcome:
        """Mask PII, run LangGraph workflow, and handle HITL interrupts."""
        t0 = time.perf_counter()
        redaction = self.guardrail.redact(message)
        vault = self._vaults.setdefault(thread_id, {})
        vault.update(redaction.vault)
        pii_count = sum(redaction.entity_counts.values())

        config = {"configurable": {"thread_id": thread_id}}
        with self.telemetry.tracer.start_as_current_span("triage.turn") as root_span:
            trace_id = format(root_span.get_span_context().trace_id, "032x")
            root_span.set_attribute("thread.id", thread_id)
            root_span.set_attribute("pii.masked_count", pii_count)

            result = self._graph.invoke(
                {
                    "customer_id": customer_id,
                    "user_message": redaction.redacted_text,
                },
                config=config,
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        route = str(result.get("route", "general"))
        self.telemetry.metrics.record_request(route=route, latency_ms=elapsed_ms, pii_count=pii_count)

        interrupts = result.get("__interrupt__")
        if interrupts:
            self.telemetry.metrics.record_interrupt()
            payload = interrupts[0].value if hasattr(interrupts[0], "value") else interrupts[0]
            return TriageOutcome(
                thread_id=thread_id,
                status="interrupted",
                reply=(
                    f"Action requires human approval: {payload.get('action')} "
                    f"for ${payload.get('amount_usd', 0.0):.2f} on {payload.get('invoice_number')}."
                ),
                route=route,
                pending_approval=dict(payload),
                pii_entities_masked=redaction.entity_counts,
                trace_id=trace_id,
            )

        raw_reply = str(result.get("reply", ""))
        final_reply = self.guardrail.rehydrate(
            raw_reply,
            vault,
            authorized=authorized_pii_rehydration,
        )
        return TriageOutcome(
            thread_id=thread_id,
            status="completed",
            reply=final_reply,
            route=route,
            pii_entities_masked=redaction.entity_counts,
            trace_id=trace_id,
        )

    def resume_approval(
        self,
        thread_id: str,
        approved: bool,
        reviewer: str = "human-operator",
        authorized_pii_rehydration: bool = False,
    ) -> TriageOutcome:
        """Resume an interrupted LangGraph thread with a human approval decision."""
        config = {"configurable": {"thread_id": thread_id}}
        with self.telemetry.tracer.start_as_current_span("triage.approve") as span:
            trace_id = format(span.get_span_context().trace_id, "032x")
            span.set_attribute("thread.id", thread_id)
            span.set_attribute("hitl.approved", approved)
            result = self._graph.invoke(
                Command(resume={"approved": approved, "reviewer": reviewer}),
                config=config,
            )

        vault = self._vaults.get(thread_id, {})
        final_reply = self.guardrail.rehydrate(
            str(result.get("reply", "")),
            vault,
            authorized=authorized_pii_rehydration,
        )
        return TriageOutcome(
            thread_id=thread_id,
            status="completed",
            reply=final_reply,
            route=str(result.get("route", "billing")),
            trace_id=trace_id,
        )
