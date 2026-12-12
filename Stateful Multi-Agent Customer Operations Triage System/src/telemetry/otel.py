"""OpenTelemetry TracerProvider with JSONL export (Arize Phoenix / Langfuse compatible) and metrics."""

from __future__ import annotations

import json
import threading
from collections.abc import Sequence
from pathlib import Path

from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult


class JsonlSpanExporter(SpanExporter):
    """Exports OpenTelemetry spans to a JSONL file for local audit and replay."""

    def __init__(self, log_path: Path | str = "logs/traces.jsonl") -> None:
        self.log_path = Path(log_path)
        self._lock = threading.Lock()

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        lines: list[str] = []
        for span in spans:
            ctx = span.get_span_context()
            duration_ms = 0.0
            if span.start_time and span.end_time:
                duration_ms = round((span.end_time - span.start_time) / 1_000_000, 3)
            record = {
                "trace_id": format(ctx.trace_id, "032x"),
                "span_id": format(ctx.span_id, "016x"),
                "name": span.name,
                "duration_ms": duration_ms,
                "attributes": dict(span.attributes or {}),
            }
            lines.append(json.dumps(record))

        with self._lock, self.log_path.open("a", encoding="utf-8") as fh:
            for ln in lines:
                fh.write(ln + "\n")
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None


class MetricsCollector:
    """Thread-safe runtime metrics exposed via /metrics."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.total_requests: int = 0
        self.route_counts: dict[str, int] = {}
        self.pii_redactions: int = 0
        self.hitl_interrupts: int = 0
        self.hitl_approved: int = 0
        self.hitl_rejected: int = 0
        self.prompt_tokens: int = 0
        self.completion_tokens: int = 0
        self._total_latency_ms: float = 0.0

    def record_request(self, route: str, latency_ms: float, pii_count: int = 0) -> None:
        with self._lock:
            self.total_requests += 1
            self.route_counts[route] = self.route_counts.get(route, 0) + 1
            self.pii_redactions += pii_count
            self._total_latency_ms += latency_ms

    def record_tokens(self, prompt_tokens: int, completion_tokens: int) -> None:
        with self._lock:
            self.prompt_tokens += prompt_tokens
            self.completion_tokens += completion_tokens

    def record_interrupt(self) -> None:
        with self._lock:
            self.hitl_interrupts += 1

    def record_approval(self, approved: bool) -> None:
        with self._lock:
            if approved:
                self.hitl_approved += 1
            else:
                self.hitl_rejected += 1

    def snapshot(self) -> dict:
        with self._lock:
            avg_lat = round(self._total_latency_ms / self.total_requests, 2) if self.total_requests else 0.0
            return {
                "total_requests": self.total_requests,
                "route_counts": dict(self.route_counts),
                "pii_redactions": self.pii_redactions,
                "hitl_interrupts": self.hitl_interrupts,
                "hitl_approved": self.hitl_approved,
                "hitl_rejected": self.hitl_rejected,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "avg_latency_ms": avg_lat,
            }


class TelemetryManager:
    """Configures OpenTelemetry TracerProvider and provides tracer + metrics."""

    def __init__(self, trace_log_path: Path | str = "logs/traces.jsonl") -> None:
        resource = Resource.create({"service.name": "cust-ops-triage"})
        self.provider = TracerProvider(resource=resource)
        self.exporter = JsonlSpanExporter(trace_log_path)
        self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        self.tracer = self.provider.get_tracer("cust_ops_triage")
        self.metrics = MetricsCollector()
