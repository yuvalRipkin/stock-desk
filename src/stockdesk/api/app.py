"""HTTP service: answer questions about one filing with the RAG pipeline or the agent.

Run with `make serve` (uvicorn on :8000) or `docker compose up api`.

    POST /ask      {question, doc_name, mode?} -> AskResponse
    GET  /health   database check; 503 when the database is down
    GET  /filings  the ingested filings

/ask reuses rag.answer() and agent.answer() unchanged: the same code the CLI and the evals run.
The chat model and the vector store (with its embedding client) are built once at startup and
shared by all requests. The answering code is synchronous, so the endpoint runs it in a worker
thread and gives up after API_REQUEST_TIMEOUT_S with a 504 (the worker thread finishes in the
background; its result is discarded).

Every error has the same body, {"error": {code, message, request_id, details?}}, and never a
stack trace: 404 unknown filing or route, 422 invalid request, 502 the LLM or embedding API
failed, 504 timeout, 503 database unavailable, 500 anything else.
"""

import asyncio
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

import openai
import sqlalchemy as sa
from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from langchain_openai import ChatOpenAI
from starlette.exceptions import HTTPException as StarletteHTTPException

from stockdesk import agent, rag
from stockdesk import observability as obs
from stockdesk.api.schemas import (
    AskRequest,
    AskResponse,
    Citation,
    ErrorResponse,
    Filing,
    FilingsResponse,
    Health,
)
from stockdesk.config import get_settings
from stockdesk.cost import cost_usd
from stockdesk.evals.groundedness import cited_pages
from stockdesk.evals.metrics import FINAL_ANSWER_LINE, is_refusal
from stockdesk.prompts import REFUSAL_PHRASE
from stockdesk.store import (
    FilingNotIngested,
    database_ok,
    get_store,
    list_filings,
    read_exhibit_cutoff,
)

log = logging.getLogger("stockdesk.api")
REQUEST_ID_HEADER = "X-Request-ID"
CLIENT_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")  # accepted from the client as-is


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
        obs.configure_logging(get_settings().log_level)
        tracing = obs.configure_tracing()
        log.info("starting", extra={"fields": {"tracing": tracing}})
    app.state.llm = build_llm()
    await run_in_threadpool(warm_store)
    yield
    if app.state.observability:
        obs.shutdown_tracing()


# --- answering --------------------------------------------------------------------------------


def final_answer(answer: str) -> str | None:
    """The text of the answer's last "Answer:" line, the refusal phrase, or None."""
    if is_refusal(answer):
        return REFUSAL_PHRASE
    lines = [line for line in answer.splitlines() if line.strip()]
    match = FINAL_ANSWER_LINE.match(lines[-1]) if lines else None
    return match.group(1).strip() if match else None


def citations(answer: str, doc_name: str, retrieved: list[int]) -> list[Citation]:
    """Pages the answer cites, in order, keeping only pages that were retrieved (a citation of
    a page the model never saw cannot be checked, so it is not returned as one)."""
    pages, _ = cited_pages(answer)
    return [Citation(doc_name=doc_name, page=p) for p in pages if p in set(retrieved)]


def answer_question(question: str, doc_name: str, mode: str, llm: Any) -> dict[str, Any]:
    """Answer with the chosen mode (sync; run in a worker thread). Raises ApiError."""
    result: agent.AgentResult | rag.RagResult
    try:
        read_exhibit_cutoff(doc_name)  # 404 before any API call if the filing is unknown
        if mode == "agent":
            result = agent.answer(question, doc_name, llm=llm)
        else:
            result = rag.answer(question, doc_name, llm=llm)
    except (FilingNotIngested, rag.FilingNotFound):
        raise ApiError(
            404, "not_found", f"unknown doc_name {doc_name!r}; see GET /filings"
        ) from None
    except openai.APITimeoutError:
        raise ApiError(504, "timeout", "the LLM API timed out") from None
    except openai.OpenAIError as e:
        raise ApiError(502, "upstream_error", f"the LLM API failed: {type(e).__name__}") from None
    except sa.exc.OperationalError:
        raise ApiError(503, "unavailable", "the database is unavailable") from None
    except rag.RagError as e:  # a setup problem, e.g. LLM_MODEL unset
        raise ApiError(500, "internal_error", str(e)) from None
    pages = list(dict.fromkeys(d.metadata["page"] for d in result.docs))
    return {
        "answer": result.answer,
        "final_answer": final_answer(result.answer),
        "citations": citations(result.answer, doc_name, pages),
        "pages_retrieved": pages,
        "input_tokens": result.input_tokens,
        "cached_input_tokens": result.cache_read_tokens,
        "output_tokens": result.output_tokens,
    }


async def run_with_timeout(fn: Callable[[], Any], timeout_s: float) -> Any:
    try:
        return await asyncio.wait_for(run_in_threadpool(fn), timeout_s)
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
        request.state.log_fields.update(mode=mode, doc_name=body.doc_name)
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
            **fields,
        )
        # logged and traced: sizes, tokens and cost; never the question or the answer
        request.state.log_fields.update(
            model=response.model,
            input_tokens=response.input_tokens,
            cached_input_tokens=response.cached_input_tokens,
            output_tokens=response.output_tokens,
            cost_usd=response.cost_usd,
            pages_retrieved=len(response.pages_retrieved),
            answer_ms=round(response.latency_ms, 1),
        )
        return response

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
