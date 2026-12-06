"""Request and response models of the HTTP service."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Mode = Literal["rag", "agent"]


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=2000)
    doc_name: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9_.-]+$",
        examples=["AMD_2022_10K"],
        description="the filing to answer from; omitted: routed from the question",
    )
    mode: Mode | None = Field(default=None, description="rag or agent; default ANSWER_MODE")


class Citation(BaseModel):
    doc_name: str
    page: int  # zero-based PDF page, as in FinanceBench (EDGAR filings: the section part)
    label: str  # how to show it, e.g. "page 47" or a section name
    url: str | None  # the PDF page (1-based #page=N) or the section; None if not available


class ToolCallOut(BaseModel):
    """One agent tool call, for display."""

    name: str
    args: dict[str, Any]  # as the model sent them
    summary: str  # what it returned, shortened: pages found, a result, an error
    ms: float | None


class FigureSource(BaseModel):
    """Where a figure in the answer came from (stockdesk.provenance)."""

    figure: str  # as written in the answer
    source: Literal["xbrl", "market_data", "filing_text", "calculation", "question", "unverified"]
    detail: str | None  # e.g. "AMD_2022_10K page 47"; None if unverified


class ResolvedFiling(BaseModel):
    """The filing a question without a doc_name was routed to (or a candidate, on a 422)."""

    doc_name: str
    company: str
    fiscal_year: int
    quarter: int | None
    report_type: Literal["10-K", "10-Q", "8-K", "earnings"]
    date: str | None  # 8-Ks: the filing date, YYYY-MM-DD
    source: Literal["financebench", "edgar"] = "financebench"
    fetched: bool = False  # fetched from EDGAR and ingested for this request


class AskResponse(BaseModel):
    request_id: str
    mode: Mode
    model: str
    doc_name: str  # the filing answered from: the request's, or the one routed to
    resolved_filing: ResolvedFiling | None  # set when the request had no doc_name
    answer: str  # the model's full reply
    final_answer: str | None  # the "Answer:" line's text, or the refusal; None if neither
    citations: list[Citation]  # pages the answer cites that were retrieved, in citation order
    pages_retrieved: list[int]  # doc_name's, in retrieval order (agent: every search, first seen)
    # doc_name first, then any other filing the agent searched (only routed questions)
    filings_searched: list[str]
    tool_calls: list[ToolCallOut]  # the agent's, in order; empty for rag
    figure_sources: list[FigureSource]  # each figure in the answer, in order
    input_tokens: int | None  # includes cached_input_tokens; and the routing call, if any
    cached_input_tokens: int | None
    output_tokens: int | None
    cost_usd: float | None  # list price (stockdesk.cost); None for an unpriced model
    latency_ms: float
    trace_id: str | None  # the request's trace (32 hex); None when tracing is off
    trace_url: str | None  # the trace in Phoenix (PHOENIX_URL); None without one


class ErrorDetail(BaseModel):
    # not_found, validation_error, ambiguous_filing, unresolved_filing, upstream_error, timeout,
    # unavailable, internal_error
    code: str
    message: str
    request_id: str
    # validation errors: [{loc, msg}]; ambiguous_filing: the candidate filings (ResolvedFiling)
    details: list[dict[str, Any]] | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail


class Health(BaseModel):
    status: Literal["ok", "unavailable"]
    database: bool


class Filing(BaseModel):
    doc_name: str
    page_count: int  # PDF pages; EDGAR filings: section parts
    exhibit_cutoff: int | None  # first exhibit page; None if no exhibits were found
    source: Literal["financebench", "edgar"] = "financebench"
    # EDGAR filings only (None for FinanceBench): from the filing's own metadata
    ticker: str | None = None
    company: str | None = None
    form: str | None = None
    fiscal_year: int | None = None
    fiscal_period: str | None = None
    period_of_report: str | None = None
    filing_date: str | None = None
    url: str | None = None  # the filing on sec.gov


class FilingsResponse(BaseModel):
    filings: list[Filing]
