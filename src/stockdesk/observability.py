"""Structured logging and OpenTelemetry tracing.

Logging: configure_logging() sends every record, uvicorn's included, to stdout as one JSON
object per line: ts, level, logger, msg, the current request_id, and any `fields` passed as
`extra={"fields": {...}}`. Callers log ids, sizes, tokens, cost and latency, never questions,
prompts, answers or keys.

Tracing: library code opens spans through tracer() (request, retrieval, model call, tool call;
see span names below). Until configure_tracing() runs they are no-ops, so the CLI, the evals and
the tests trace nothing. The service calls it at startup: TRACING=console (default) prints one
JSON span per line, TRACING=otlp (or any OTEL_EXPORTER_OTLP_ENDPOINT) exports over OTLP/HTTP,
TRACING=off disables it.
"""

import contextvars
import json
import logging
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter

from stockdesk.cost import cost_usd

request_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "request_id", default=None
)

# Span names
REQUEST_SPAN = "stockdesk.request"
RETRIEVAL_SPAN = "stockdesk.retrieval"
LLM_SPAN = "stockdesk.llm"
TOOL_SPAN = "stockdesk.tool"
ROUTING_SPAN = "stockdesk.routing"

_provider: trace.TracerProvider | None = None  # set by configure_tracing (or a test)


class JsonFormatter(logging.Formatter):
    """One JSON object per record."""

    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        request_id = request_id_var.get()
        if request_id:
            entry["request_id"] = request_id
        fields = getattr(record, "fields", None)
        if isinstance(fields, dict):
            entry.update(fields)
        if record.exc_info:  # server-side only; never in an HTTP response
            entry["exc_type"] = record.exc_info[0].__name__ if record.exc_info[0] else None
            entry["exc"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str)


def configure_logging(level: str = "INFO") -> None:
    """Route all logging (uvicorn's too) through one JSON handler on stdout."""
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level.upper())
    for name in ("uvicorn", "uvicorn.error"):
        logger = logging.getLogger(name)
        logger.handlers = []
        logger.propagate = True
    # the service logs one "request" line per request itself (with request_id, tokens, cost)
    access = logging.getLogger("uvicorn.access")
    access.handlers, access.propagate = [], False
    # httpx logs every request URL at INFO; keep it to warnings
    logging.getLogger("httpx").setLevel(logging.WARNING)


CLI_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def configure_cli_logging(level: str = "INFO") -> None:
    """Plain-text logging for the command-line tools (their results go to stdout via print)."""
    logging.basicConfig(level=level.upper(), format=CLI_FORMAT, stream=sys.stderr)
    logging.getLogger("httpx").setLevel(logging.WARNING)


def configure_tracing(mode: str | None = None) -> str:
    """Install the tracer provider for the service; returns the mode used."""
    global _provider
    mode = (mode or os.environ.get("TRACING") or "").lower()
    if not mode:
        mode = "otlp" if os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT") else "console"
    if mode == "off":
        return mode
    provider = TracerProvider(resource=Resource.create({"service.name": "stockdesk"}))
    if mode == "otlp":
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        exporter: Any = OTLPSpanExporter()  # endpoint and headers from OTEL_EXPORTER_OTLP_*
    else:
        exporter = ConsoleSpanExporter(formatter=lambda span: span.to_json(indent=None) + "\n")
    provider.add_span_processor(BatchSpanProcessor(exporter))
    _provider = provider
    return mode


def shutdown_tracing() -> None:
    if isinstance(_provider, TracerProvider):
        _provider.shutdown()


def tracer() -> trace.Tracer:
    """The stockdesk tracer: a no-op until configure_tracing() (or a test) sets a provider."""
    if _provider is None:
        return trace.NoOpTracer()
    return _provider.get_tracer("stockdesk")


@contextmanager
def span(name: str, **attributes: Any) -> Iterator[trace.Span]:
    """A span with the given attributes (None values are skipped)."""
    with tracer().start_as_current_span(name) as s:
        set_attributes(s, **attributes)
        yield s


def set_attributes(s: trace.Span, **attributes: Any) -> None:
    for key, value in attributes.items():
        if value is not None:
            s.set_attribute(f"stockdesk.{key}", value)


def record_llm_usage(s: trace.Span, model: str | None, usage: dict[str, Any] | None) -> None:
    """Token and cost attributes of one model call, from LangChain usage_metadata."""
    usage = usage or {}
    cached = (usage.get("input_token_details") or {}).get("cache_read")
    set_attributes(
        s,
        model=model,
        input_tokens=usage.get("input_tokens"),
        cached_input_tokens=cached,
        output_tokens=usage.get("output_tokens"),
        cost_usd=cost_usd(model, usage.get("input_tokens"), usage.get("output_tokens"), cached),
    )
