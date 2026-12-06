"""HTTP service: answer questions about one filing with the RAG pipeline or the agent.

Run with `make serve` (uvicorn on :8000) or `docker compose up api`.

    GET  /         the UI (static/)
    POST /ask      {question, doc_name?, mode?} -> AskResponse
    GET  /filings/{doc_name}/pages/{page}   one page's text (a live filing: a section part)
    GET  /pdfs/{doc_name}.pdf               a FinanceBench filing's PDF, read-only
    GET  /health   database check; 503 when the database is down
    GET  /filings  the ingested filings

Without a doc_name, /ask first routes the question to a filing (stockdesk.live: the ingested
filings, else EDGAR when EDGAR_IDENTITY is set, fetching and ingesting it) and returns the
filing it chose; a question that matches several filings, or none, is a 422 listing the
candidates. /ask reuses rag.answer() and agent.answer() unchanged: the same code the CLI and
the evals run.
The chat model and the vector store (with its embedding client) are built once at startup and
shared by all requests. The answering code is synchronous, so the endpoint runs it in a worker
thread and gives up after API_REQUEST_TIMEOUT_S with a 504 (the worker thread finishes in the
background; its result is discarded).

Every error has the same body, {"error": {code, message, request_id, details?}}, and never a
stack trace: 404 unknown filing or route, 422 invalid request or no single filing to route
to, 502 the LLM or embedding API
failed, 504 timeout, 503 database unavailable, 500 anything else.
"""

import asyncio
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import openai
import sqlalchemy as sa
from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from langchain_openai import ChatOpenAI
from opentelemetry import trace
from starlette.exceptions import HTTPException as StarletteHTTPException

from stockdesk import agent, live, rag, routing
from stockdesk import observability as obs
from stockdesk.answer_format import final_answer
from stockdesk.answering import AnswerError, FilingNotFound
from stockdesk.api import display
from stockdesk.api.schemas import (
    AskRequest,
    AskResponse,
    ErrorResponse,
    Filing,
    FilingsResponse,
    Health,
    ResolvedFiling,
)
from stockdesk.config import get_settings
from stockdesk.cost import cost_usd
from stockdesk.deadline import DeadlineExceeded, check, remaining, request_deadline
from stockdesk.store import (
    database_ok,
    get_store,
    list_filings,
    read_exhibit_cutoff,
    read_filing,
    read_pages,
    read_sections,
)

log = logging.getLogger("stockdesk.api")
STATIC_DIR = Path(__file__).parent / "static"  # the UI: plain HTML, CSS and JS, no build step
REQUEST_ID_HEADER = "X-Request-ID"
CLIENT_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")  # accepted from the client as-is


# the page loads only its own script and styles, and talks only to this API
PAGE_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
        "frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
}


class ApiError(Exception):
    """An error with its HTTP status and error code, rendered as the common error body."""

    def __init__(self, status: int, code: str, message: str, details: list[Any] | None = None):
        super().__init__(message)
        self.status, self.code, self.message, self.details = status, code, message, details


# --- startup ----------------------------------------------------------------------------------


def build_llm() -> Any:
    """The chat model shared by all requests (None if LLM_MODEL is unset; /ask then fails)."""
    settings = get_settings()
    if not settings.llm_model:
        return None
    return ChatOpenAI(model=settings.llm_model, temperature=0, **settings.openai_client_options())


def warm_store() -> None:
    """Build the vector store and its embedding client now rather than on the first request.
    A database that is down at startup is not fatal: /health reports it, /ask retries."""
    try:
        get_store()
    except Exception as e:  # noqa: BLE001 - startup must survive a database that is not up yet
        log.warning(
            "vector store not ready at startup", extra={"fields": {"error": type(e).__name__}}
        )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    if app.state.observability:
        settings = get_settings()
        obs.configure_logging(settings.log_level)
        tracing = obs.configure_tracing(
            settings.tracing,
            settings.otel_exporter_otlp_endpoint,
            settings.trace_content,
            settings.phoenix_project_name,
        )
        log.info("starting", extra={"fields": {"tracing": tracing}})
    app.state.llm = build_llm()
    await run_in_threadpool(warm_store)
    yield
    if app.state.observability:
        obs.shutdown_tracing()


# --- answering --------------------------------------------------------------------------------


def resolve_filing(question: str, llm: Any) -> routing.Resolution:
    """Route a question without a doc_name to one filing. Raises ApiError (422) if it matches
    several filings (their list is the error's details) or none."""
    resolution = live.resolve_live(question, llm)  # may fetch the filing from EDGAR
    if resolution.status == "ambiguous":
        details = [c.to_dict() for c in resolution.candidates]
        raise ApiError(422, "ambiguous_filing", resolution.message, details)
    if resolution.status == "unresolved":
        raise ApiError(422, "unresolved_filing", resolution.message, [])
    return resolution


def answer_question(question: str, doc_name: str | None, mode: str, llm: Any) -> dict[str, Any]:
    """Answer with the chosen mode (sync; run in a worker thread), routing the question to a
    filing first if doc_name is None, within API_REQUEST_TIMEOUT_S in total. Raises ApiError."""
    limit = get_settings().api_request_timeout_s
    with request_deadline(limit):
        try:
            fields = _answer_question(question, doc_name, mode, llm)
            check("returning the answer")  # finished, but too late: the client was told 504
            return fields
        except DeadlineExceeded:
            raise ApiError(504, "timeout", f"no answer within {limit:g} s") from None


def _answer_question(question: str, doc_name: str | None, mode: str, llm: Any) -> dict[str, Any]:
    result: agent.AgentResult | rag.RagResult
    resolution: routing.Resolution | None = None
    try:
        if doc_name is None:
            resolution = resolve_filing(question, llm)
            assert resolution.filing is not None
            doc_name = resolution.filing.doc_name
        read_exhibit_cutoff(doc_name)  # 404 before any answering call if the filing is unknown
        if mode == "agent" and resolution is not None:  # open setting: may search others
            result = agent.answer(question, None, llm=llm, routed=resolution.filing)
        elif mode == "agent":
            result = agent.answer(question, doc_name, llm=llm)
        else:
            result = rag.answer(question, doc_name, llm=llm)
    except FilingNotFound:
        raise ApiError(
            404, "not_found", f"unknown doc_name {doc_name!r}; see GET /filings"
        ) from None
    except openai.APITimeoutError:
        if (remaining() or 1.0) <= 0:  # the request's deadline, not one slow call
            raise ApiError(504, "timeout", "no answer within the request deadline") from None
        raise ApiError(504, "timeout", "the LLM API timed out") from None
    except openai.OpenAIError as e:
        raise ApiError(502, "upstream_error", f"the LLM API failed: {type(e).__name__}") from None
    except sa.exc.OperationalError:
        raise ApiError(503, "unavailable", "the database is unavailable") from None
    except AnswerError as e:  # a setup problem, e.g. LLM_MODEL unset
        raise ApiError(500, "internal_error", str(e)) from None
    searched = list(dict.fromkeys([doc_name, *(d.metadata["doc_name"] for d in result.docs)]))
    pages = list(
        dict.fromkeys(d.metadata["page"] for d in result.docs if d.metadata["doc_name"] == doc_name)
    )
    routed = resolution.filing if resolution is not None else None

    def plus(tokens: int | None, field: str) -> int | None:
        """The answer's tokens plus the routing call's, if there was one."""
        routing_tokens = getattr(resolution, field) if resolution is not None else 0
        return None if tokens is None else tokens + routing_tokens

    return {
        "doc_name": doc_name,
        "resolved_filing": (
            ResolvedFiling(**routed.to_dict(), fetched=resolution.fetched)
            if routed and resolution is not None
            else None
        ),
        "answer": result.answer,
        "final_answer": final_answer(result.answer),
        "citations": display.citations(
            result.answer, doc_name, pages, display.page_sections(result.docs, doc_name)
        ),
        "pages_retrieved": pages,
        "filings_searched": searched,
        "tool_calls": display.tool_calls(result),
        "figure_sources": display.sources(question, result),
        "input_tokens": plus(result.input_tokens, "input_tokens"),
        "cached_input_tokens": plus(result.cache_read_tokens, "cache_read_tokens"),
        "output_tokens": plus(result.output_tokens, "output_tokens"),
    }


def trace_url(phoenix_url: str | None, trace_id: str | None) -> str | None:
    """The trace's page in Phoenix (its /redirects/traces route finds the project)."""
    if not phoenix_url or not trace_id:
        return None
    return f"{phoenix_url.rstrip('/')}/redirects/traces/{trace_id}"


# the work holds itself to the deadline (answer_question); this only bounds a call that does not
DEADLINE_GRACE_S = 5.0


async def run_with_timeout(fn: Callable[[], Any], timeout_s: float) -> Any:
    try:
        return await asyncio.wait_for(run_in_threadpool(fn), timeout_s + DEADLINE_GRACE_S)
    except TimeoutError:
        raise ApiError(504, "timeout", f"no answer within {timeout_s:g} s") from None


# --- app --------------------------------------------------------------------------------------


def error_response(
    request: Request, status: int, code: str, message: str, details: list[Any] | None = None
) -> JSONResponse:
    body = {
        "error": {
            "code": code,
            "message": message,
            "request_id": getattr(request.state, "request_id", ""),
        }
    }
    if details is not None:
        body["error"]["details"] = details
    headers = {REQUEST_ID_HEADER: body["error"]["request_id"]}
    return JSONResponse(status_code=status, content=body, headers=headers)


def create_app(observability: bool = True) -> FastAPI:
    """The app. observability=False skips configuring logging and tracing (tests)."""
    app = FastAPI(title="stock-desk", version="0.1.0", lifespan=lifespan)
    app.state.observability = observability
    errors: dict[int | str, dict[str, Any]] = {
        code: {"model": ErrorResponse} for code in (404, 422, 500, 502, 503, 504)
    }

    @app.middleware("http")
    async def request_id(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        client_id = request.headers.get(REQUEST_ID_HEADER, "")
        rid = client_id if CLIENT_REQUEST_ID.match(client_id) else uuid.uuid4().hex
        request.state.request_id = rid
        request.state.log_fields = {}
        token = obs.request_id_var.set(rid)
        start = time.perf_counter()
        status = 500
        try:
            with obs.span(
                obs.REQUEST_SPAN,
                request_id=rid,
                **{"http.method": request.method, "http.route": request.url.path},
            ) as s:
                request.state.trace_id = obs.trace_id(s)
                response = await call_next(request)
                status = response.status_code
                obs.set_attributes(s, **{"http.status_code": status}, **request.state.log_fields)
            response.headers[REQUEST_ID_HEADER] = rid
            return response
        finally:
            fields = {
                "method": request.method,
                "path": request.url.path,
                "status": status,
                "latency_ms": round((time.perf_counter() - start) * 1000, 1),
                **request.state.log_fields,
            }
            log.info("request", extra={"fields": fields})
            obs.request_id_var.reset(token)

    @app.exception_handler(ApiError)
    async def api_error(request: Request, exc: ApiError) -> JSONResponse:
        request.state.log_fields["error"] = exc.code
        return error_response(request, exc.status, exc.code, exc.message, exc.details)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        details = [
            {"loc": [str(x) for x in e.get("loc", ())], "msg": e.get("msg", "")}
            for e in exc.errors()
        ]  # without the submitted input, so a question is never echoed back in an error
        return error_response(request, 422, "validation_error", "invalid request", details)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = "not_found" if exc.status_code == 404 else "http_error"
        return error_response(request, exc.status_code, code, str(exc.detail))

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception) -> JSONResponse:
        # the traceback goes to the server log only, never into the response
        log.error("unhandled error", exc_info=exc)
        return error_response(request, 500, "internal_error", "internal error")

    @app.post("/ask", response_model=AskResponse, responses=errors)
    async def ask(body: AskRequest, request: Request) -> AskResponse:
        settings = get_settings()
        mode = body.mode or settings.answer_mode
        request.state.log_fields.update(mode=mode, doc_name=body.doc_name, routed=not body.doc_name)
        start = time.perf_counter()
        llm = request.app.state.llm
        if llm is None:
            raise ApiError(500, "internal_error", "LLM_MODEL is not set")
        fields = await run_with_timeout(
            lambda: answer_question(body.question, body.doc_name, mode, llm),
            settings.api_request_timeout_s,
        )
        response = AskResponse(
            request_id=request.state.request_id,
            mode=mode,
            model=settings.llm_model or "",
            cost_usd=cost_usd(
                settings.llm_model,
                fields["input_tokens"],
                fields["output_tokens"],
                fields["cached_input_tokens"],
            ),
            latency_ms=(time.perf_counter() - start) * 1000,
            trace_id=request.state.trace_id,
            trace_url=trace_url(settings.phoenix_url, request.state.trace_id),
            **fields,
        )
        # the request span's input and output in Phoenix (TRACE_CONTENT); never in the logs
        obs.record_io(trace.get_current_span(), body.question, response.answer)
        # logged and traced: sizes, tokens and cost; never the question or the answer
        request.state.log_fields.update(
            doc_name=response.doc_name,
            model=response.model,
            input_tokens=response.input_tokens,
            cached_input_tokens=response.cached_input_tokens,
            output_tokens=response.output_tokens,
            cost_usd=response.cost_usd,
            pages_retrieved=len(response.pages_retrieved),
            answer_ms=round(response.latency_ms, 1),
        )
        return response

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html", headers=PAGE_HEADERS)

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/pdfs/{name}", include_in_schema=False)
    async def pdf(name: str) -> FileResponse:
        """A FinanceBench filing's PDF, read-only, for citation links (GET only)."""
        path = display.pdf_file(name.removesuffix(".pdf")) if name.endswith(".pdf") else None
        if path is None:
            raise ApiError(404, "not_found", "no such PDF")
        return FileResponse(
            path,
            media_type="application/pdf",
            headers={"Content-Disposition": "inline", "X-Content-Type-Options": "nosniff"},
        )

    @app.get("/filings/{doc_name}/pages/{page}", include_in_schema=False)
    async def page_view(doc_name: str, page: int) -> HTMLResponse:
        """One page of a filing as escaped text: for live filings, the citation target (a
        section part, with its section and a link to the filing on sec.gov)."""
        if not display.PDF_NAME.match(doc_name) or page < 0:
            raise ApiError(404, "not_found", "no such page")
        try:
            text = (await run_in_threadpool(read_pages, doc_name, [page])).get(page)
            meta = await run_in_threadpool(read_filing, doc_name) or {}
            section = (await run_in_threadpool(read_sections, doc_name, [page])).get(page)
        except FilingNotFound:
            text = None
        except sa.exc.OperationalError:
            raise ApiError(503, "unavailable", "the database is unavailable") from None
        if text is None:
            raise ApiError(404, "not_found", "no such page")
        return HTMLResponse(
            display.page_html(doc_name, page, text, section, meta), headers=PAGE_HEADERS
        )

    @app.get("/health", response_model=Health, responses={503: {"model": Health}})
    async def health() -> JSONResponse:
        ok = await run_in_threadpool(database_ok)
        body = Health(status="ok" if ok else "unavailable", database=ok)
        return JSONResponse(status_code=200 if ok else 503, content=body.model_dump())

    @app.get("/filings", response_model=FilingsResponse, responses=errors)
    async def filings() -> FilingsResponse:
        try:
            rows = await run_in_threadpool(list_filings)
        except sa.exc.OperationalError:
            raise ApiError(503, "unavailable", "the database is unavailable") from None
        return FilingsResponse(filings=[Filing(**r) for r in rows])

    return app


app = create_app()
