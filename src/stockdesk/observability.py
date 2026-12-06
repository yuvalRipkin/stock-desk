"""Structured logging and OpenTelemetry tracing.

Logging: configure_logging() sends every record, uvicorn's included, to stdout as one JSON
object per line: ts, level, logger, msg, the current request_id, and any `fields` passed as
`extra={"fields": {...}}`. Callers log ids, sizes, tokens, cost and latency, never questions,
prompts, answers or keys.

Tracing: library code opens spans through tracer() (request, routing, agent, retrieval, model
call, tool call; see span names below). Until configure_tracing() runs they are no-ops, so the
CLI and the tests trace nothing, and the evals only with TRACING set. The service calls it at
startup: TRACING=console (default) prints one JSON span per line, TRACING=otlp (or any
OTEL_EXPORTER_OTLP_ENDPOINT, e.g. Phoenix on :6006) exports over OTLP/HTTP, TRACING=off
disables it.

Spans carry OpenInference attributes, which Arize Phoenix displays: the span kind (CHAIN,
AGENT, LLM, TOOL, RETRIEVER), the model, token counts and cost; and, unless TRACE_CONTENT=false,
the prompts, replies, tool arguments and results and retrieved pages (truncated to
MAX_CONTENT_CHARS). Logs never carry content. The OpenInference LangChain instrumentor is not
used: it would add a second span for every model and tool call these spans already cover.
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

from stockdesk.cost import cost_parts, cost_usd

request_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "request_id", default=None
)

# Span names
REQUEST_SPAN = "stockdesk.request"
RETRIEVAL_SPAN = "stockdesk.retrieval"
LLM_SPAN = "stockdesk.llm"
TOOL_SPAN = "stockdesk.tool"
ROUTING_SPAN = "stockdesk.routing"
AGENT_SPAN = "stockdesk.agent"
EDGAR_SPAN = "stockdesk.edgar"  # finding (and fetching, ingesting) a live filing on EDGAR
MARKET_SPAN = "stockdesk.market"  # a market-data request (yfinance, or Alpha Vantage over MCP)

# OpenInference span kinds, by span name (Phoenix groups and renders spans by kind)
SPAN_KIND = "openinference.span.kind"
SPAN_KINDS = {
    REQUEST_SPAN: "CHAIN",
    ROUTING_SPAN: "LLM",
    AGENT_SPAN: "AGENT",
    RETRIEVAL_SPAN: "RETRIEVER",
    LLM_SPAN: "LLM",
    TOOL_SPAN: "TOOL",
    EDGAR_SPAN: "TOOL",
    MARKET_SPAN: "TOOL",
}
MAX_CONTENT_CHARS = 20_000  # per attribute: a page, a prompt message or a tool result
PROJECT = "stockdesk"  # the Phoenix project spans are filed under
ROLES = {"system": "system", "human": "user", "ai": "assistant", "tool": "tool"}

_provider: trace.TracerProvider | None = None  # set by configure_tracing (or a test)
_content = True  # TRACE_CONTENT, set by configure_tracing (or a test)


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


def enable_stack_dumps() -> None:
    """`kill -USR1 <pid>` prints every thread's Python stack to stderr: for finding where a
    long CLI run (an eval, a re-judge) waits. A no-op where SIGUSR1 does not exist."""
    import faulthandler
    import signal

    if not hasattr(signal, "SIGUSR1"):
        return
    try:
        faulthandler.register(signal.SIGUSR1, all_threads=True)
    except (AttributeError, ValueError, OSError):  # stderr without a file descriptor (tests)
        pass


def configure_cli_logging(level: str = "INFO") -> None:
    """Plain-text logging for the command-line tools (their results go to stdout via print)."""
    logging.basicConfig(level=level.upper(), format=CLI_FORMAT, stream=sys.stderr)
    for name in ("httpx", "httpx2"):  # one line per request otherwise (the OpenAI SDK: httpx2)
        logging.getLogger(name).setLevel(logging.WARNING)
    enable_stack_dumps()


def configure_tracing(
    mode: str | None = None,
    endpoint: str | None = None,
    content: bool = True,
    project: str | None = None,
) -> str:
    """Install the tracer provider; returns the mode used. Arguments come from the settings
    (TRACING, OTEL_EXPORTER_OTLP_ENDPOINT, TRACE_CONTENT, PHOENIX_PROJECT_NAME, so .env works
    for `make serve` too); mode and endpoint fall back to the process environment."""
    global _provider, _content
    endpoint = endpoint or os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT")
    mode = (mode or os.environ.get("TRACING") or "").lower()
    if not mode:
        mode = "otlp" if endpoint else "console"
    if mode == "off":
        return mode
    _content = content
    resource = Resource.create(
        {"service.name": "stockdesk", "openinference.project.name": project or PROJECT}
    )
    provider = TracerProvider(resource=resource)
    if mode == "otlp":
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        # a base endpoint, as in OTEL_EXPORTER_OTLP_ENDPOINT: traces go to its /v1/traces
        url = f"{endpoint.rstrip('/')}/v1/traces" if endpoint else None
        exporter: Any = OTLPSpanExporter(endpoint=url)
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
    """A span with its OpenInference kind and the given attributes (None values are skipped)."""
    with tracer().start_as_current_span(name) as s:
        if name in SPAN_KINDS:
            s.set_attribute(SPAN_KIND, SPAN_KINDS[name])
        set_attributes(s, **attributes)
        yield s


def trace_id(s: trace.Span | None = None) -> str | None:
    """The 32-hex trace id of a span (default: the current one), or None when not tracing."""
    context = (s or trace.get_current_span()).get_span_context()
    return format(context.trace_id, "032x") if context.is_valid else None


def content_enabled() -> bool:
    """TRACE_CONTENT (default true): put prompts, replies and tool I/O on spans."""
    return _content


def _clip(text: str) -> str:
    return text if len(text) <= MAX_CONTENT_CHARS else text[:MAX_CONTENT_CHARS] + " [truncated]"


def _text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, default=str)


def record_io(s: trace.Span, input: Any = None, output: Any = None) -> None:
    """input.value / output.value: what Phoenix shows as a span's input and output."""
    if not content_enabled():
        return
    if input is not None:
        s.set_attribute("input.value", _clip(_text(input)))
    if output is not None:
        s.set_attribute("output.value", _clip(_text(output)))


def record_llm_io(s: trace.Span, messages: list[Any], reply: Any) -> None:
    """A model call's prompt messages and reply (LangChain messages), as OpenInference
    llm.input_messages / llm.output_messages, with the reply's tool calls."""
    if not content_enabled():
        return
    for i, m in enumerate(messages):
        prefix = f"llm.input_messages.{i}.message"
        s.set_attribute(f"{prefix}.role", ROLES.get(getattr(m, "type", ""), "user"))
        s.set_attribute(f"{prefix}.content", _clip(_text(getattr(m, "content", m))))
    out = "llm.output_messages.0.message"
    s.set_attribute(f"{out}.role", "assistant")
    text = getattr(reply, "text", None)
    s.set_attribute(f"{out}.content", _clip(text if isinstance(text, str) else _text(reply)))
    calls = getattr(reply, "tool_calls", None) or []
    for j, call in enumerate(calls):
        tc = f"{out}.tool_calls.{j}.tool_call.function"
        s.set_attribute(f"{tc}.name", call["name"])
        s.set_attribute(f"{tc}.arguments", _clip(_text(call.get("args") or {})))
    last = messages[-1] if messages else None
    record_io(s, getattr(last, "content", None), text or (calls and _text(calls)) or None)


def record_tool(s: trace.Span, name: str, args: Any, reply: str | None) -> None:
    """A tool call's name, parameters and result."""
    s.set_attribute("tool.name", name)
    if content_enabled():
        s.set_attribute("tool.parameters", _clip(_text(args)))
    record_io(s, args, reply)


def record_documents(s: trace.Span, query: str, docs: list[Any]) -> None:
    """A retrieval's query and the pages it returned (id "doc_name:page", content, metadata)."""
    record_io(s, query, None)
    for i, d in enumerate(docs):
        prefix = f"retrieval.documents.{i}.document"
        meta = getattr(d, "metadata", {}) or {}
        s.set_attribute(f"{prefix}.id", f"{meta.get('doc_name')}:{meta.get('page')}")
        s.set_attribute(f"{prefix}.metadata", _text(meta))
        if content_enabled():
            s.set_attribute(f"{prefix}.content", _clip(getattr(d, "page_content", "")))


def set_attributes(s: trace.Span, **attributes: Any) -> None:
    for key, value in attributes.items():
        if value is not None:
            s.set_attribute(f"stockdesk.{key}", value)


def record_llm_usage(s: trace.Span, model: str | None, usage: dict[str, Any] | None) -> None:
    """Token and cost attributes of one model call, from LangChain usage_metadata."""
    usage = usage or {}
    cached = (usage.get("input_token_details") or {}).get("cache_read")
    tokens_in, tokens_out = usage.get("input_tokens"), usage.get("output_tokens")
    cost = cost_usd(model, tokens_in, tokens_out, cached)
    set_attributes(
        s,
        model=model,
        input_tokens=tokens_in,
        cached_input_tokens=cached,
        output_tokens=tokens_out,
        cost_usd=cost,
    )
    # the same, as OpenInference attributes (Phoenix's model, token and cost columns)
    openinference: dict[str, Any] = {
        "llm.model_name": model,
        "llm.provider": "openai",
        "llm.system": "openai",
        "llm.token_count.prompt": tokens_in,
        "llm.token_count.completion": tokens_out,
        "llm.token_count.total": (
            tokens_in + tokens_out if tokens_in is not None and tokens_out is not None else None
        ),
        "llm.token_count.prompt_details.cache_read": cached,
        "llm.cost.total": cost,
    }
    parts = cost_parts(model, tokens_in, tokens_out, cached)
    if parts is not None:
        openinference["llm.cost.prompt"], openinference["llm.cost.completion"] = parts
    for key, value in openinference.items():
        if value is not None:
            s.set_attribute(key, value)
