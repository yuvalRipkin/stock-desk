"""Live SEC filings in the open setting: route to EDGAR when nothing ingested fits.

resolve_live() is routing.resolve() plus one step: when the ingested filings do not hold the
filing the question asks for (an unknown company, a year or quarter that is not ingested, or no
year at all, meaning the latest), it finds that filing on EDGAR by the filing's own fiscal
metadata, ingests it, and routes there. The evals use routing.resolve() only, so FinanceBench
results never depend on EDGAR. Without EDGAR_IDENTITY this is routing.resolve().
"""

import logging
import re
from functools import cache
from typing import Any

from langchain_openai import ChatOpenAI
from rapidfuzz import fuzz, process

from stockdesk import edgar_source, routing
from stockdesk import observability as obs
from stockdesk.answering import AnswerError
from stockdesk.config import get_settings
from stockdesk.edgar_source import EdgarNotFound, FilingRef
from stockdesk.ingestion import edgar as edgar_ingest
from stockdesk.routing import COMPANY_ALIASES, FilingInfo, FilingQuery, Resolution, normalize

log = logging.getLogger("stockdesk.live")
EDGAR_DOC_NAME = re.compile(
    r"^(?P<ticker>[A-Z0-9.-]+)_(?P<form>10K|10Q|8K)_(?P<acc>\d{10}-\d{2}-\d{6})$"
)
TICKER_MATCH = 90  # fuzzy score a registrant name needs (0-100)


def edgar_enabled() -> bool:
    return bool(get_settings().edgar_identity)


# --- company -> ticker --------------------------------------------------------------------------


def registrant_key(name: str) -> str:
    """normalize(), also dropping a trailing "com" (the SEC lists "AMAZON COM INC")."""
    key = normalize(name)
    return key[:-3] if key.endswith("com") and len(key) > 6 else key


def ticker_for(company: str, known: list[FilingInfo] | None = None) -> str | None:
    """The SEC ticker a company name means: a ticker of an ingested filing of that company, a
    FinanceBench alias that is a ticker, an exact ticker or registrant name, else a clear fuzzy
    match on registrant names. None if unknown or ambiguous."""
    tickers = edgar_source.company_tickers()
    by_ticker = {t: name for t, name in tickers}
    q = normalize(company)
    if not q:
        return None
    for f in known or []:
        if f.ticker and q in {normalize(f.ticker), normalize(f.registrant or "")}:
            return f.ticker
    for key, aliases in COMPANY_ALIASES.items():  # FinanceBench names: AMEX -> AXP
        names = {normalize(a) for a in aliases} | {normalize(key)}
        if q in names:
            listed = [a.upper() for a in aliases if a.upper() in by_ticker]
            if listed:
                return listed[0]
    if company.strip().upper() in by_ticker:
        return company.strip().upper()
    registrants: dict[str, str] = {}
    for t, name in tickers:  # the SEC's list puts the main share class first
        registrants.setdefault(registrant_key(name), t)
    q = registrant_key(company)
    if q in registrants:
        return registrants[q]
    best = process.extract(q, list(registrants), scorer=fuzz.ratio, limit=2)
    if not best or best[0][1] < TICKER_MATCH:
        return None
    if len(best) > 1 and best[1][1] >= best[0][1] - routing.FUZZY_MARGIN:
        return None  # two registrants fit about as well: don't guess
    return registrants[best[0][0]]


# --- which filing -------------------------------------------------------------------------------


def exact(resolution: Resolution, q: FilingQuery) -> bool:
    """True if the routed filing is the one asked for: the year named and matched, and the
    report type and quarter matched where named."""
    f = resolution.filing
    if resolution.status != "resolved" or f is None or q.fiscal_year is None:
        return False
    if f.fiscal_year != q.fiscal_year:
        return False
    if q.report_type is not None and f.report_type != q.report_type:
        return False
    return q.quarter is None or f.quarter == q.quarter


def wanted_form(q: FilingQuery) -> tuple[str, str | None]:
    """The EDGAR form and dei fiscal period a query asks for. An earnings release is an 8-K."""
    if q.report_type in ("8-K", "earnings"):
        return "8-K", None
    if q.report_type == "10-Q" or (q.report_type is None and q.quarter):
        return "10-Q", f"Q{q.quarter}" if q.quarter else None
    return "10-K", "FY"


def info_for(ref: FilingRef) -> FilingInfo:
    info = routing.edgar_info({**edgar_ingest.filing_meta(ref), "source": "edgar"})
    if info is None:
        raise EdgarNotFound(f"{ref.doc_name}: no fiscal year in its metadata")
    return info


def resolve_live(question: str, llm: Any = None) -> Resolution:
    """routing.resolve(), then EDGAR when the ingested filings don't hold the filing asked for
    (see the module docstring). EDGAR failures fall back to the offline result."""
    if llm is None:
        settings = get_settings()
        if not settings.llm_model:
            raise AnswerError("LLM_MODEL is not set. Add LLM_MODEL=<model name> to .env.")
        llm = ChatOpenAI(
            model=settings.llm_model, temperature=0, **settings.openai_client_options()
        )
    q, usage = routing.extract(question, llm)
    filings = routing.catalog()
    resolution = routing.route(q, filings)
    resolution.input_tokens = usage["input_tokens"]
    resolution.output_tokens = usage["output_tokens"]
    resolution.cache_read_tokens = usage["cache_read_tokens"]
    if not edgar_enabled() or not q.company or exact(resolution, q):
        return resolution
    if resolution.status == "ambiguous" and len({c.company for c in resolution.candidates}) > 1:
        return resolution  # several companies: EDGAR can't settle which
    with obs.span(obs.EDGAR_SPAN) as s:
        s.set_attribute("tool.name", "edgar.find_and_ingest")
        try:
            ticker = ticker_for(q.company, filings)
            if ticker is None:
                obs.record_io(s, q.model_dump(), "no ticker")
                return resolution
            form, period = wanted_form(q)
            obs.set_attributes(s, ticker=ticker, form=form, fiscal_period=period)
            ref = edgar_source.find_filing(ticker, form, q.fiscal_year, period)
            fetched = edgar_ingest.fetch_and_ingest(ref)
            live = info_for(ref)
            obs.set_attributes(s, doc_name=ref.doc_name, fetched=fetched)
            obs.record_io(s, q.model_dump(), ref.doc_name)
        except (EdgarNotFound, edgar_source.EdgarNotConfigured) as e:
            log.info("edgar fallback skipped", extra={"fields": {"reason": str(e)}})
            obs.record_io(s, q.model_dump(), f"not found: {e}")
            return resolution
    out = Resolution("resolved", q, filing=live, fetched=fetched)
    out.input_tokens, out.output_tokens = resolution.input_tokens, resolution.output_tokens
    out.cache_read_tokens = resolution.cache_read_tokens
    return out


# --- the agent's live tools (open setting) -------------------------------------------------------


def ensure_ingested(doc_name: str) -> bool:
    """Ingest a live filing named by its EDGAR doc_name (TICKER_FORM_ACCESSION) if it isn't
    yet; False if doc_name is not one or EDGAR is off."""
    m = EDGAR_DOC_NAME.match(doc_name)
    if m is None or not edgar_enabled():
        return False
    ref = edgar_source.ref_for_accession(m["ticker"], m["acc"])
    edgar_ingest.fetch_and_ingest(ref)
    return True


def edgar_listing(company: str, known: list[FilingInfo]) -> str:
    """Recent 10-K / 10-Q filings of a company on EDGAR that are not ingested yet, one per line,
    with their period of report (searchable by doc_name; ingested on the first search). Empty if
    EDGAR is off or the company unknown."""
    if not edgar_enabled():
        return ""
    try:
        ticker = ticker_for(company, known)
        if ticker is None:
            return ""
        refs = edgar_source.list_filings(ticker)
    except (EdgarNotFound, edgar_source.EdgarNotConfigured):
        return ""
    have = {f.doc_name for f in known}
    lines = [
        f"{r.doc_name}: {r.company}, {r.form}, period of report {r.period_of_report}, "
        f"filed {r.filing_date}"
        for r in refs
        if r.doc_name not in have
    ]
    return "\n".join(lines)


@cache
def filing_facts_binding(doc_name: str) -> tuple[str, str]:
    """(ticker, default fiscal period) of an ingested filing, for get_financial_facts bound to
    it (AGENT_XBRL): its company's SEC ticker and its own fiscal year (and quarter)."""
    info = next((f for f in routing.catalog() if f.doc_name == doc_name), None)
    if info is None:
        info = routing.parse_doc_name(doc_name)
    if info is None:
        raise EdgarNotFound(f"no company and fiscal period known for {doc_name!r}")
    ticker = info.ticker or ticker_for(info.company_name) or ticker_for(info.company)
    if ticker is None:
        raise EdgarNotFound(f"no SEC ticker found for {info.company_name}")
    period = f"{info.fiscal_year}-Q{info.quarter}" if info.quarter else f"{info.fiscal_year}-FY"
    return ticker, period


def financial_facts(ticker: str, concept: str, period: str | None, explain: bool = True) -> str:
    """get_financial_facts' reply: one XBRL fact with its tag, period and filing. explain: say
    why a lookup failed (closest names, not reported, periods it has); off only for 026."""
    fact = edgar_source.get_fact(ticker, concept, period, explain=explain)
    span = f"{fact.period_start} to {fact.period_end}" if fact.period_start else fact.period_end
    value = f"{fact.value:,.0f}" if abs(fact.value) >= 1000 else f"{fact.value:g}"
    millions = (
        f" ({fact.value / 1e6:,.1f} million)"
        if fact.unit.upper() == "USD" and abs(fact.value) >= 1e6
        else ""
    )
    return (
        f"XBRL fact: {fact.label} [{fact.concept}] = {value} {fact.unit}{millions}; "
        f"fiscal {fact.fiscal_year} {fact.fiscal_period} ({span}); "
        f"from {fact.form} filed {fact.filing_date}, accession {fact.accession}"
    )
