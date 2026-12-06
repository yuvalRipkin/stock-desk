"""HTTP service tests: the real rag.answer() and agent graph, with a fake chat model, fake
retrieval and a fake database. No network."""

import time

import httpx
import openai
import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from stockdesk import rag, routing
from stockdesk.agent import graph
from stockdesk.answering import FilingNotFound
from stockdesk.api import app as api
from stockdesk.api.schemas import AskResponse, ErrorResponse
from stockdesk.routing import FilingQuery

RAG_ANSWER = "Figures:\n- Revenue: $23,601 million (page 47; page 99)\n\nAnswer: $23,601 million."


def usage(i: int, o: int, cached: int = 0) -> dict:
    return {
        "input_tokens": i,
        "output_tokens": o,
        "total_tokens": i + o,
        "input_token_details": {"cache_read": cached},
    }


class FakeChat:
    """A chat model: invoke() returns the scripted replies (or raises / sleeps); its structured
    output (the router) returns `route`."""

    def __init__(
        self,
        replies=None,
        error: Exception | None = None,
        sleep: float = 0.0,
        route: FilingQuery | None = None,
    ):
        self.replies = list(replies or [])
        self.error, self.sleep, self.route = error, sleep, route

    def with_structured_output(self, schema, include_raw=False):
        chat = self

        class Router:
            def invoke(self, messages):
                if chat.error:
                    raise chat.error
                raw = AIMessage(content="{}", usage_metadata=usage(100, 10))
                return {"raw": raw, "parsed": chat.route, "parsing_error": None}

        return Router()

    def invoke(self, messages):
        if self.sleep:
            time.sleep(self.sleep)
        if self.error:
            raise self.error
        return self.replies.pop(0)

    def bind_tools(self, tools, tool_choice=None):
        return self


def fake_retriever(question: str, doc_name: str, k: int | None) -> list[Document]:
    docs = [
        Document(page_content=f"page {p} text", metadata={"doc_name": doc_name, "page": p})
        for p in (47, 66)
    ]
    return docs


FILINGS = ["AMD_2015_10K", "AMD_2022_10K", "PEPSICO_2023_8K_dated-2023-05-05",
           "PEPSICO_2023_8K_dated-2023-05-30"]  # fmt: skip


def check_filing(doc_name: str) -> int | None:
    if doc_name != "AMD_2022_10K":
        raise FilingNotFound(doc_name)
    return 108


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch):
    """client(llm, **settings) -> TestClient with the fake chat model and fake data."""
    clients = []

    def make(llm: FakeChat | None, **update) -> TestClient:
        settings = api.get_settings().model_copy(
            update={
                "llm_model": "gpt-5.4-mini",
                "answer_mode": "rag",
                "retriever": "expand",
                "api_request_timeout_s": 5.0,
                **update,
            }
        )
        for module in (api, rag, graph):
            monkeypatch.setattr(module, "get_settings", lambda: settings)
        monkeypatch.setattr(api, "build_llm", lambda: llm)
        monkeypatch.setattr(api, "warm_store", lambda: None)
        monkeypatch.setattr(api, "read_exhibit_cutoff", check_filing)
        monkeypatch.setattr(routing, "list_filings", lambda: [{"doc_name": d} for d in FILINGS])
        monkeypatch.setattr(rag, "get_retriever", lambda name: fake_retriever)
        monkeypatch.setattr(graph, "get_retriever", lambda name: fake_retriever)
        c = TestClient(api.create_app(observability=False), raise_server_exceptions=False)
        c.__enter__()  # runs the lifespan
        clients.append(c)
        return c

    yield make
    for c in clients:
        c.__exit__(None, None, None)


def ask(c: TestClient, **body):
    return c.post(
        "/ask", json={"question": "What was revenue?", "doc_name": "AMD_2022_10K", **body}
    )


def assert_error(response: httpx.Response, status: int, code: str) -> dict:
    assert response.status_code == status, response.text
    body = ErrorResponse.model_validate(response.json()).error
    assert body.code == code
    assert body.request_id and response.headers["X-Request-ID"] == body.request_id
    assert "Traceback" not in response.text
    return response.json()["error"]


# --- /ask -------------------------------------------------------------------------------------


def test_ask_rag(client):
    c = client(FakeChat([AIMessage(content=RAG_ANSWER, usage_metadata=usage(4000, 200, 1000))]))

    response = ask(c, mode="rag")

    assert response.status_code == 200
    body = AskResponse.model_validate(response.json())
    assert body.mode == "rag" and body.model == "gpt-5.4-mini"
    assert body.answer == RAG_ANSWER
    assert body.final_answer == "$23,601 million."
    assert body.pages_retrieved == [47, 66]
    # page 99 is cited but was never retrieved, so it is not returned as a citation
    assert [(x.doc_name, x.page) for x in body.citations] == [("AMD_2022_10K", 47)]
    assert (body.input_tokens, body.cached_input_tokens, body.output_tokens) == (4000, 1000, 200)
    assert body.cost_usd == pytest.approx((3000 * 0.75 + 1000 * 0.075 + 200 * 4.5) / 1e6)
    assert body.latency_ms >= 0 and response.headers["X-Request-ID"] == body.request_id


def test_ask_defaults_to_the_configured_mode(client):
    c = client(FakeChat([AIMessage(content="Answer: 1", usage_metadata=usage(1, 1))]))
    assert ask(c).json()["mode"] == "rag"


def test_ask_agent(client):
    replies = [
        AIMessage(
            content="",
            tool_calls=[{"name": "search_filings", "args": {"query": "revenue"}, "id": "c1"}],
            usage_metadata=usage(500, 20),
        ),
        AIMessage(
            content="Revenue (page 66).\nAnswer: $23.6 billion", usage_metadata=usage(900, 40)
        ),
    ]
    c = client(FakeChat(replies))

    body = AskResponse.model_validate(ask(c, mode="agent").json())

    assert body.mode == "agent"
    assert body.final_answer == "$23.6 billion"
    assert body.pages_retrieved == [47, 66]
    assert [x.page for x in body.citations] == [66]
    assert (body.input_tokens, body.output_tokens) == (1400, 60)


def test_ask_without_doc_name_routes_the_question(client):
    reply = AIMessage(content=RAG_ANSWER, usage_metadata=usage(4000, 200, 1000))
    c = client(
        FakeChat(
            [reply],
            route=FilingQuery(company="AMD", fiscal_year=2022, quarter=None, report_type=None),
        )
    )

    response = c.post("/ask", json={"question": "What was AMD's FY2022 revenue?"})

    assert response.status_code == 200, response.text
    body = AskResponse.model_validate(response.json())
    assert body.doc_name == "AMD_2022_10K"
    assert body.resolved_filing is not None
    assert body.resolved_filing.model_dump() == {
        "doc_name": "AMD_2022_10K",
        "company": "AMD",
        "fiscal_year": 2022,
        "quarter": None,
        "report_type": "10-K",
        "date": None,
        "source": "financebench",
        "fetched": False,
    }
    assert [(x.doc_name, x.page) for x in body.citations] == [("AMD_2022_10K", 47)]
    # the routing call's tokens are included
    assert (body.input_tokens, body.cached_input_tokens, body.output_tokens) == (4100, 1000, 210)


def test_routed_agent_may_search_other_filings(client):
    replies = [
        AIMessage(
            content="",
            tool_calls=[
                {"name": "search_filings", "args": {"query": "r", "doc_name": None}, "id": "c1"},
                {
                    "name": "search_filings",
                    "args": {"query": "r", "doc_name": "AMD_2015_10K"},
                    "id": "c2",
                },
            ],
            usage_metadata=usage(500, 20),
        ),
        AIMessage(content="Up (page 66).\nAnswer: up", usage_metadata=usage(900, 40)),
    ]
    route = FilingQuery(company="AMD", fiscal_year=2022, quarter=None, report_type=None)
    c = client(FakeChat(replies, route=route))

    response = c.post("/ask", json={"question": "AMD revenue vs 2015?", "mode": "agent"})

    body = AskResponse.model_validate(response.json())
    assert body.doc_name == "AMD_2022_10K"
    assert body.filings_searched == ["AMD_2022_10K", "AMD_2015_10K"]
    assert body.pages_retrieved == [47, 66]  # AMD_2022_10K's pages only
    assert (body.input_tokens, body.output_tokens) == (1500, 70)


def test_ask_with_doc_name_does_not_route(client):
    reply = AIMessage(content="Answer: 1", usage_metadata=usage(1, 1))
    body = ask(client(FakeChat([reply]))).json()  # FakeChat has no route: routing would fail
    assert body["doc_name"] == "AMD_2022_10K" and body["resolved_filing"] is None


def test_ambiguous_question_is_422_with_candidates(client):
    llm = FakeChat(
        route=FilingQuery(company="PepsiCo", fiscal_year=2023, quarter=None, report_type="8-K")
    )
    response = client(llm).post("/ask", json={"question": "What did PepsiCo's 8-K say?"})
    error = assert_error(response, 422, "ambiguous_filing")
    assert [d["doc_name"] for d in error["details"]] == [
        "PEPSICO_2023_8K_dated-2023-05-05",
        "PEPSICO_2023_8K_dated-2023-05-30",
    ]
    assert error["details"][0]["company"] == "PepsiCo"


def test_unresolved_question_is_422(client):
    llm = FakeChat(
        route=FilingQuery(company="Initech", fiscal_year=2022, quarter=None, report_type=None)
    )
    response = client(llm).post("/ask", json={"question": "What was Initech's revenue?"})
    error = assert_error(response, 422, "unresolved_filing")
    assert error["details"] == [] and "Initech" in error["message"]


def test_refusal_is_the_final_answer(client):
    c = client(
        FakeChat([AIMessage(content="Not found in the filing.", usage_metadata=usage(1, 1))])
    )
    assert ask(c).json()["final_answer"] == "Not found in the filing"


def test_client_request_id_is_echoed(client):
    c = client(FakeChat([AIMessage(content="Answer: 1", usage_metadata=usage(1, 1))]))
    response = c.post(
        "/ask",
        json={"question": "q", "doc_name": "AMD_2022_10K"},
        headers={"X-Request-ID": "abc-123"},
    )
    assert response.json()["request_id"] == "abc-123"


# --- errors -----------------------------------------------------------------------------------


def test_unknown_doc_name_is_404_without_calling_the_llm(client):
    llm = FakeChat(error=AssertionError("the LLM must not be called"))
    error = assert_error(ask(client(llm), doc_name="NOPE_2022_10K"), 404, "not_found")
    assert "NOPE_2022_10K" in error["message"]


def test_filing_without_chunks_is_404(client, monkeypatch):
    c = client(FakeChat())
    monkeypatch.setattr(rag, "get_retriever", lambda name: lambda q, d, k: [])
    assert_error(ask(c), 404, "not_found")


def test_unknown_route_is_404_with_the_common_body(client):
    assert_error(client(FakeChat()).get("/nope"), 404, "not_found")


@pytest.mark.parametrize(
    "body",
    [
        {"doc_name": "AMD_2022_10K"},  # no question
        {"question": "q", "doc_name": ""},  # omit doc_name to route; empty is invalid
        {"question": "", "doc_name": "AMD_2022_10K"},
        {"question": "q", "doc_name": "AMD_2022_10K", "mode": "turbo"},
        {"question": "q", "doc_name": "../etc/passwd"},
        {"question": "q", "doc_name": "AMD_2022_10K", "extra": 1},
    ],
)
def test_invalid_request_is_422(client, body):
    response = client(FakeChat()).post("/ask", json=body)
    error = assert_error(response, 422, "validation_error")
    assert error["details"] and all({"loc", "msg"} == set(d) for d in error["details"])
    assert "passwd" not in response.text  # the submitted input is not echoed


def test_llm_failure_is_502(client):
    request = httpx.Request("POST", "https://api.openai.test/v1/chat/completions")
    llm = FakeChat(error=openai.APIConnectionError(request=request))
    error = assert_error(ask(client(llm)), 502, "upstream_error")
    assert "APIConnectionError" in error["message"]


def test_llm_timeout_is_504(client):
    request = httpx.Request("POST", "https://api.openai.test/v1/chat/completions")
    assert_error(ask(client(FakeChat(error=openai.APITimeoutError(request)))), 504, "timeout")


def test_request_timeout_is_504(client):
    reply = AIMessage(content="Answer: 1", usage_metadata=usage(1, 1))
    c = client(FakeChat([reply], sleep=0.5), api_request_timeout_s=0.05)
    error = assert_error(ask(c), 504, "timeout")
    assert "0.05" in error["message"]


def test_database_down_during_ask_is_503(client, monkeypatch):
    c = client(FakeChat())

    def down(doc_name):
        raise sa.exc.OperationalError("SELECT", {}, Exception("connection refused"))

    monkeypatch.setattr(api, "read_exhibit_cutoff", down)
    assert_error(ask(c), 503, "unavailable")


def test_unexpected_error_is_500_without_details(client):
    error = assert_error(
        ask(client(FakeChat(error=RuntimeError("secret detail")))), 500, "internal_error"
    )
    assert "secret detail" not in error["message"]


def test_missing_llm_model_is_500(client):
    assert_error(ask(client(None)), 500, "internal_error")


# --- /health and /filings ---------------------------------------------------------------------


def test_health_ok_and_down(client, monkeypatch):
    c = client(FakeChat())
    monkeypatch.setattr(api, "database_ok", lambda: True)
    assert c.get("/health").json() == {"status": "ok", "database": True}
    monkeypatch.setattr(api, "database_ok", lambda: False)
    response = c.get("/health")
    assert response.status_code == 503
    assert response.json() == {"status": "unavailable", "database": False}


def test_filings(client, monkeypatch):
    c = client(FakeChat())
    rows = [{"doc_name": "AMD_2022_10K", "page_count": 121, "exhibit_cutoff": 108}]
    monkeypatch.setattr(api, "list_filings", lambda: rows)
    [filing] = c.get("/filings").json()["filings"]
    assert filing.items() >= rows[0].items() and filing["source"] == "financebench"


def test_filings_with_the_database_down_is_503(client, monkeypatch):
    c = client(FakeChat())

    def down():
        raise sa.exc.OperationalError("SELECT", {}, Exception("connection refused"))

    monkeypatch.setattr(api, "list_filings", down)
    assert_error(c.get("/filings"), 503, "unavailable")


def test_openapi_documents_the_error_body(client):
    spec = client(FakeChat()).get("/openapi.json").json()
    assert "ErrorResponse" in spec["components"]["schemas"]
    assert set(spec["paths"]) == {"/ask", "/health", "/filings"}


# --- observability ----------------------------------------------------------------------------

import json  # noqa: E402
import logging  # noqa: E402

from opentelemetry.sdk.trace import TracerProvider  # noqa: E402
from opentelemetry.sdk.trace.export import SimpleSpanProcessor  # noqa: E402
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (  # noqa: E402
    InMemorySpanExporter,
)

from stockdesk import observability as obs  # noqa: E402

SECRET_QUESTION = "What was revenue? zebra-7781"


def test_tracing_is_off_in_tests():
    assert obs._provider is None
    assert not obs.tracer().start_span("x").is_recording()


def test_request_is_logged_as_fields_without_the_question_or_answer(client, caplog):
    c = client(FakeChat([AIMessage(content=RAG_ANSWER, usage_metadata=usage(4000, 200, 1000))]))
    with caplog.at_level(logging.INFO, logger="stockdesk.api"):
        response = c.post("/ask", json={"question": SECRET_QUESTION, "doc_name": "AMD_2022_10K"})
    [record] = [r for r in caplog.records if r.getMessage() == "request"]
    fields = record.fields
    assert fields["status"] == 200 and fields["path"] == "/ask" and fields["mode"] == "rag"
    assert (fields["input_tokens"], fields["output_tokens"]) == (4000, 200)
    assert fields["cost_usd"] == response.json()["cost_usd"]
    assert fields["latency_ms"] >= 0
    line = obs.JsonFormatter().format(record)
    assert "zebra-7781" not in line and "23,601" not in line  # no question, no answer


def test_error_requests_log_the_error_code(client, caplog):
    with caplog.at_level(logging.INFO, logger="stockdesk.api"):
        ask(client(FakeChat()), doc_name="NOPE")
    [record] = [r for r in caplog.records if r.getMessage() == "request"]
    assert record.fields["status"] == 404 and record.fields["error"] == "not_found"


def test_json_formatter_adds_request_id_and_fields():
    token = obs.request_id_var.set("rid-1")
    try:
        record = logging.LogRecord("x", logging.INFO, __file__, 1, "hello", None, None)
        record.fields = {"tokens": 5}
        entry = json.loads(obs.JsonFormatter().format(record))
    finally:
        obs.request_id_var.reset(token)
    assert entry["msg"] == "hello" and entry["request_id"] == "rid-1" and entry["tokens"] == 5
    assert entry["level"] == "INFO" and "ts" in entry


@pytest.fixture
def spans(monkeypatch):
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(obs, "_provider", provider)
    return exporter


def test_rag_request_spans(client, spans):
    c = client(FakeChat([AIMessage(content=RAG_ANSWER, usage_metadata=usage(4000, 200, 1000))]))
    ask(c, mode="rag")
    by_name = {s.name: s for s in spans.get_finished_spans()}
    assert set(by_name) == {obs.REQUEST_SPAN, obs.RETRIEVAL_SPAN, obs.LLM_SPAN}
    llm = by_name[obs.LLM_SPAN].attributes
    assert llm["stockdesk.input_tokens"] == 4000 and llm["stockdesk.cached_input_tokens"] == 1000
    assert llm["stockdesk.cost_usd"] == pytest.approx(0.003225)
    request = by_name[obs.REQUEST_SPAN]
    assert request.attributes["stockdesk.http.status_code"] == 200
    assert request.attributes["stockdesk.cost_usd"] == pytest.approx(0.003225)
    # retrieval and the model call are children of the request
    for name in (obs.RETRIEVAL_SPAN, obs.LLM_SPAN):
        assert by_name[name].context.trace_id == request.context.trace_id


def test_agent_request_spans_cover_model_and_tool_calls(client, spans):
    replies = [
        AIMessage(
            content="",
            tool_calls=[{"name": "search_filings", "args": {"query": "revenue"}, "id": "c1"}],
            usage_metadata=usage(500, 20),
        ),
        AIMessage(content="Answer: 1", usage_metadata=usage(900, 40)),
    ]
    ask(client(FakeChat(replies)), mode="agent")
    names = [s.name for s in spans.get_finished_spans()]
    assert names.count(obs.LLM_SPAN) == 2
    assert names.count(obs.TOOL_SPAN) == 1 and names.count(obs.RETRIEVAL_SPAN) == 1
    tool = next(s for s in spans.get_finished_spans() if s.name == obs.TOOL_SPAN)
    assert tool.attributes["stockdesk.tool"] == "search_filings"


def test_configure_tracing_modes(monkeypatch):
    monkeypatch.setattr(obs, "_provider", None)
    monkeypatch.setattr(obs, "_content", True)  # restored after the content=False call below
    monkeypatch.delenv("TRACING", raising=False)
    assert obs.configure_tracing("off") == "off" and obs._provider is None
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://127.0.0.1:4318")
    assert obs.configure_tracing() == "otlp"
    obs._provider.shutdown()
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT")
    assert obs.configure_tracing() == "console"
    obs._provider.shutdown()
    # explicit arguments (the settings) beat the environment; the endpoint gets /v1/traces
    assert obs.configure_tracing(None, "http://127.0.0.1:6006/", content=False) == "otlp"
    exporter = obs._provider._active_span_processor._span_processors[0].span_exporter
    assert exporter._endpoint == "http://127.0.0.1:6006/v1/traces" and obs._content is False
    obs._provider.shutdown()


def test_warm_store_logs_instead_of_failing(monkeypatch, caplog):
    def down():
        raise sa.exc.OperationalError("SELECT", {}, Exception("connection refused"))

    monkeypatch.setattr(api, "get_store", down)
    with caplog.at_level(logging.WARNING, logger="stockdesk.api"):
        api.warm_store()
    [record] = caplog.records
    assert record.getMessage() == "vector store not ready at startup"
    assert record.fields == {"error": "OperationalError"}


def test_ask_returns_tool_calls_and_figure_sources(client):
    replies = [
        AIMessage(
            content="",
            tool_calls=[
                {"name": "search_filings", "args": {"query": "revenue"}, "id": "c1"},
                {"name": "calculate", "args": {"expression": "47 * 2"}, "id": "c2"},
            ],
            usage_metadata=usage(500, 20),
        ),
        AIMessage(content="Doubled: 94 (page 47).\nAnswer: 94", usage_metadata=usage(900, 40)),
    ]
    body = AskResponse.model_validate(ask(client(FakeChat(replies)), mode="agent").json())
    assert [(t.name, t.summary) for t in body.tool_calls] == [
        ("search_filings", "pages 47, 66"),
        ("calculate", "94"),
    ]
    assert [(f.figure, f.source) for f in body.figure_sources] == [("94", "calculation")]
    rag_body = ask(client(FakeChat([AIMessage(content=RAG_ANSWER, usage_metadata=usage(1, 1))])))
    assert rag_body.json()["tool_calls"] == []


# --- Phoenix: OpenInference attributes, one trace per request, trace links --------------------


def test_one_trace_per_request_with_openinference_attributes(client, spans):
    replies = [
        AIMessage(
            content="",
            tool_calls=[{"name": "search_filings", "args": {"query": "revenue"}, "id": "c1"}],
            usage_metadata=usage(500, 20),
        ),
        AIMessage(content="Answer: 1", usage_metadata=usage(900, 40, 100)),
    ]
    route = FilingQuery(company="AMD", fiscal_year=2022, quarter=None, report_type=None)
    c = client(FakeChat(replies, route=route), phoenix_url="http://localhost:6006/")
    body = c.post("/ask", json={"question": "AMD FY2022 revenue?", "mode": "agent"}).json()

    finished = spans.get_finished_spans()
    kinds = [s.attributes.get("openinference.span.kind") for s in finished]
    assert sorted(kinds) == sorted(["LLM", "RETRIEVER", "TOOL", "LLM", "LLM", "AGENT", "CHAIN"])
    assert len({s.context.trace_id for s in finished}) == 1  # routing, agent, tools: one trace
    request = next(s for s in finished if s.name == obs.REQUEST_SPAN)
    assert body["trace_id"] == format(request.context.trace_id, "032x")
    assert body["trace_url"] == f"http://localhost:6006/redirects/traces/{body['trace_id']}"
    assert request.attributes["input.value"] == "AMD FY2022 revenue?"
    assert request.attributes["output.value"] == "Answer: 1"

    final = [s for s in finished if s.name == obs.LLM_SPAN][-1].attributes
    assert final["llm.model_name"] == "gpt-5.4-mini"
    assert (final["llm.token_count.prompt"], final["llm.token_count.completion"]) == (900, 40)
    assert final["llm.token_count.total"] == 940
    assert final["llm.token_count.prompt_details.cache_read"] == 100
    assert final["llm.cost.total"] == pytest.approx((800 * 0.75 + 100 * 0.075 + 40 * 4.5) / 1e6)
    assert final["llm.cost.prompt"] + final["llm.cost.completion"] == pytest.approx(
        final["llm.cost.total"]
    )
    assert final["llm.input_messages.0.message.role"] == "system"
    assert final["llm.output_messages.0.message.content"] == "Answer: 1"
    first = [s for s in finished if s.name == obs.LLM_SPAN][0].attributes
    assert first["llm.output_messages.0.message.tool_calls.0.tool_call.function.name"] == (
        "search_filings"
    )
    routing_span = next(s for s in finished if s.name == obs.ROUTING_SPAN).attributes
    assert routing_span["llm.input_messages.1.message.content"] == "AMD FY2022 revenue?"
    tool = next(s for s in finished if s.name == obs.TOOL_SPAN).attributes
    assert tool["tool.name"] == "search_filings" and "revenue" in tool["tool.parameters"]
    retrieval = next(s for s in finished if s.name == obs.RETRIEVAL_SPAN).attributes
    assert retrieval["retrieval.documents.0.document.id"] == "AMD_2022_10K:47"
    assert retrieval["retrieval.documents.0.document.content"] == "page 47 text"


def test_trace_content_off_keeps_counts_and_drops_content(client, spans, monkeypatch):
    monkeypatch.setattr(obs, "_content", False)
    c = client(FakeChat([AIMessage(content=RAG_ANSWER, usage_metadata=usage(10, 2))]))
    ask(c, mode="rag")
    for s in spans.get_finished_spans():
        keys = set(s.attributes)
        assert not any(k.endswith(".content") or k in ("input.value", "output.value") for k in keys)
    llm = next(s for s in spans.get_finished_spans() if s.name == obs.LLM_SPAN).attributes
    assert llm["llm.token_count.prompt"] == 10 and llm["llm.model_name"] == "gpt-5.4-mini"


def test_no_trace_id_when_tracing_is_off(client):
    c = client(
        FakeChat([AIMessage(content="Answer: 1", usage_metadata=usage(1, 1))]),
        phoenix_url="http://localhost:6006",
    )
    body = ask(c).json()
    assert body["trace_id"] is None and body["trace_url"] is None


def test_long_content_is_truncated(spans):
    with obs.span(obs.TOOL_SPAN) as s:
        obs.record_tool(s, "calculate", {"expression": "1"}, "x" * (obs.MAX_CONTENT_CHARS + 50))
    [finished] = spans.get_finished_spans()
    assert finished.attributes["output.value"].endswith(" [truncated]")
    assert finished.attributes["openinference.span.kind"] == "TOOL"
