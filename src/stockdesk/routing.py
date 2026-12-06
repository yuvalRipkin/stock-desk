"""Document routing: find the filing a free-text question is about.

One structured-output LLM call extracts the company, fiscal year, quarter and report type the
question names (extract). The rest is deterministic (choose): the company is matched against
the ingested filings by normalized name, ticker alias or fuzzy match, then the company's filings
are narrowed by year, report type and quarter. With no year, the latest filing wins; with no
report type, the 10-K. Anything left with more than one filing, or more than one company, is
ambiguous and returned as candidates rather than guessed.

Filing facts come from the doc_name (COMPANY_YEAR[Qn]_TYPE[_dated-YYYY-MM-DD]), so the filings
table needs no new columns.
"""

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from rapidfuzz import fuzz

from stockdesk import observability as obs
from stockdesk.answering import AnswerError
from stockdesk.config import get_settings
from stockdesk.prompts import ROUTER_PROMPT
from stockdesk.store import list_filings

ReportType = Literal["10-K", "10-Q", "8-K", "earnings"]

DOC_NAME = re.compile(
    r"^(?P<company>.+?)_(?P<year>\d{4})(?:Q(?P<quarter>[1-4]))?_(?P<type>10K|10Q|8K|EARNINGS)"
    r"(?:_dated[-_](?P<date>\d{4}-\d{2}-\d{2}))?$",
    re.IGNORECASE,
)
TYPES: dict[str, ReportType] = {"10K": "10-K", "10Q": "10-Q", "8K": "8-K", "EARNINGS": "earnings"}

# Other names a company goes by, keyed by the doc_name's company part: display name, ticker(s),
# common short names and former names. A company without an entry matches on that key alone.
COMPANY_ALIASES: dict[str, list[str]] = {
    "3M": ["3M", "MMM"],
    "ACTIVISIONBLIZZARD": ["Activision Blizzard", "ATVI", "Activision"],
    "ADOBE": ["Adobe", "ADBE"],
    "AES": ["AES Corporation", "AES"],
    "AMAZON": ["Amazon", "Amazon.com", "AMZN"],
    "AMCOR": ["Amcor", "AMCR"],
    "AMD": ["AMD", "Advanced Micro Devices"],
    "AMERICANEXPRESS": ["American Express", "AXP", "Amex"],
    "AMERICANWATERWORKS": ["American Water Works", "AWK", "American Water"],
    "BESTBUY": ["Best Buy", "BBY"],
    "BLOCK": ["Block", "Square", "SQ", "XYZ"],
    "BOEING": ["Boeing", "BA"],
    "COCACOLA": ["Coca-Cola", "KO", "Coke"],
    "CORNING": ["Corning", "GLW"],
    "COSTCO": ["Costco", "COST", "Costco Wholesale"],
    "CVSHEALTH": ["CVS Health", "CVS"],
    "FOOTLOCKER": ["Foot Locker", "FL"],
    "GENERALMILLS": ["General Mills", "GIS"],
    "JOHNSON_JOHNSON": ["Johnson & Johnson", "JNJ", "J&J"],
    "JPMORGAN": ["JPMorgan", "JPM", "JPMorgan Chase", "JP Morgan"],
    "KRAFTHEINZ": ["Kraft Heinz", "KHC"],
    "LOCKHEEDMARTIN": ["Lockheed Martin", "LMT"],
    "MGMRESORTS": ["MGM Resorts", "MGM"],
    "MICROSOFT": ["Microsoft", "MSFT"],
    "NETFLIX": ["Netflix", "NFLX"],
    "NIKE": ["Nike", "NKE"],
    "PAYPAL": ["PayPal", "PYPL"],
    "PEPSICO": ["PepsiCo", "PEP", "Pepsi"],
    "PFIZER": ["Pfizer", "PFE"],
    "ULTABEAUTY": ["Ulta Beauty", "ULTA"],
    "VERIZON": ["Verizon", "VZ"],
    "WALMART": ["Walmart", "WMT", "Wal-Mart"],
}
# dropped before comparing names, so "The Coca-Cola Company" matches "Coca-Cola"
NAME_STOPWORDS = {
    "the", "and", "inc", "incorporated", "corp", "corporation", "company", "co", "plc", "ltd",
    "limited", "group", "holdings", "international",
}  # fmt: skip
FUZZY_MIN_CHARS = 4  # shorter names (tickers) match exactly or not at all
PARTIAL_MIN_CHARS = 5  # a name this long may match a longer one it is part of ("Lockheed")
FUZZY_THRESHOLD = 90  # a fuzzy match needs at least this score (0-100)
FUZZY_MARGIN = 3  # companies within this many points of the best are all candidates


@dataclass(frozen=True)
class FilingInfo:
    doc_name: str
    company: str  # the doc_name's company part, upper case, e.g. "AMERICANEXPRESS"
    fiscal_year: int
    quarter: int | None  # 1-4 for quarterly reports and quarterly earnings; else None
    report_type: ReportType
    date: str | None = None  # 8-Ks: the filing date in the doc_name, YYYY-MM-DD
    source: str = "financebench"  # or "edgar": fetched live, metadata from the filing itself
    registrant: str | None = None  # EDGAR: the company as registered, e.g. "Apple Inc."
    ticker: str | None = None  # EDGAR: the ticker it was fetched by
    period_of_report: str | None = None  # EDGAR: YYYY-MM-DD, the end of the period it covers
    filing_date: str | None = None  # EDGAR: YYYY-MM-DD, when it was filed

    @property
    def company_name(self) -> str:
        aliases = COMPANY_ALIASES.get(self.company)
        if aliases:
            return aliases[0]
        return self.registrant or self.company.replace("_", " ").title()

    def describe(self) -> str:
        """e.g. 'AMD_2022_10K: AMD, 10-K, fiscal 2022'."""
        period = f"fiscal {self.fiscal_year}" + (f" Q{self.quarter}" if self.quarter else "")
        dated = f", dated {self.date}" if self.date else ""
        if self.source == "edgar":  # the dates a question about "since it was filed" needs
            dated += f", period ended {self.period_of_report}" if self.period_of_report else ""
            dated += f", filed {self.filing_date}" if self.filing_date else ""
        return f"{self.doc_name}: {self.company_name}, {self.report_type}, {period}{dated}"

    def to_dict(self) -> dict[str, Any]:
        """The fields a client sees (ResolvedFiling)."""
        d = asdict(self)
        return {
            k: d[k] for k in ("doc_name", "fiscal_year", "quarter", "report_type", "date", "source")
        } | {"company": self.company_name}


def parse_doc_name(doc_name: str) -> FilingInfo | None:
    """The filing facts in a FinanceBench-style doc_name, or None if it does not follow it."""
    m = DOC_NAME.match(doc_name)
    if m is None:
        return None
    return FilingInfo(
        doc_name=doc_name,
        company=m["company"].upper(),
        fiscal_year=int(m["year"]),
        quarter=int(m["quarter"]) if m["quarter"] else None,
        report_type=TYPES[m["type"].upper()],
        date=m["date"],
    )


def company_key(ticker: str) -> str:
    """The company key for a live filing's ticker: the FinanceBench company that has it as an
    alias (so AXP files under AMERICANEXPRESS), else the ticker itself."""
    t = normalize(ticker)
    return next((k for k, names in COMPANY_ALIASES.items() if t in map(normalize, names)), ticker)


def edgar_info(row: dict[str, Any]) -> FilingInfo | None:
    """A live EDGAR filing's facts from its filings row (the filing's own dei metadata).
    8-Ks have no fiscal period; their year and date are the period of report's."""
    form, ticker = row.get("form"), row.get("ticker")
    types: dict[str, ReportType] = {"10-K": "10-K", "10-Q": "10-Q", "8-K": "8-K"}
    if form not in types or not ticker:
        return None
    period = (row.get("fiscal_period") or "").upper()
    year = row.get("fiscal_year")
    date = None
    if form == "8-K":
        date = row.get("period_of_report") or row.get("filing_date")
        year = int(date[:4]) if date else None
    if year is None:
        return None
    return FilingInfo(
        doc_name=row["doc_name"],
        company=company_key(ticker).upper(),
        fiscal_year=int(year),
        quarter=int(period[1]) if period in ("Q1", "Q2", "Q3", "Q4") else None,
        report_type=types[form],
        date=date,
        source="edgar",
        registrant=row.get("company"),
        ticker=ticker.upper(),
        period_of_report=row.get("period_of_report"),
        filing_date=row.get("filing_date"),
    )


def catalog() -> list[FilingInfo]:
    """Every ingested filing whose doc_name can be parsed."""
    parsed = (
        edgar_info(row) if row.get("source") == "edgar" else parse_doc_name(row["doc_name"])
        for row in list_filings()
    )
    return [f for f in parsed if f is not None]


# --- company matching -------------------------------------------------------------------------


def normalize(name: str) -> str:
    """Lower case, letters and digits only, without stopwords or spaces: 'J&J' -> 'jj'."""
    words = re.sub(r"[^a-z0-9]+", " ", name.lower().replace("'s", "").replace("&", " and "))
    return "".join(w for w in words.split() if w not in NAME_STOPWORDS)


def company_names(company: str) -> set[str]:
    """Normalized names a company key matches: the key itself and its aliases."""
    return {normalize(n) for n in [company.replace("_", " "), *COMPANY_ALIASES.get(company, [])]}


def name_score(query: str, name: str) -> float:
    """100 for an exact match; else fuzzy similarity of two normalized names (0 if too short)."""
    if query == name:
        return 100.0
    if min(len(query), len(name)) < FUZZY_MIN_CHARS:
        return 0.0
    score = fuzz.ratio(query, name)
    if min(len(query), len(name)) >= PARTIAL_MIN_CHARS:
        score = max(score, fuzz.partial_ratio(query, name))
    return float(score)


def match_companies(
    query: str, companies: set[str], extra_names: dict[str, set[str]] | None = None
) -> list[str]:
    """The companies a name refers to: every exact match, else the fuzzy matches near the
    best one. Empty if nothing scores FUZZY_THRESHOLD. More than one means ambiguous."""
    q = normalize(query)
    if not q:
        return []
    extra = extra_names or {}

    def names(c: str) -> set[str]:
        return company_names(c) | extra.get(c, set())

    exact = sorted(c for c in companies if q in names(c))
    if exact:
        return exact
    scores = {c: max(name_score(q, n) for n in names(c)) for c in companies}
    best = max(scores.values(), default=0.0)
    if best < FUZZY_THRESHOLD:
        return []
    return sorted(c for c, s in scores.items() if s >= best - FUZZY_MARGIN)


# --- choosing a filing ------------------------------------------------------------------------


class FilingQuery(BaseModel):
    """What the question says about its filing. Every field is null when the question does not
    say it."""

    company: str | None = Field(description="The company, as named in the question.")
    fiscal_year: int | None = Field(
        description="Four-digit fiscal year the question asks about; the latest if several."
    )
    quarter: int | None = Field(
        description="Fiscal quarter 1-4, only if the question is about a quarter."
    )
    report_type: ReportType | None = Field(
        description="10-K, 10-Q, 8-K or earnings (release), only if the question names one."
    )


def narrow(pool: list[FilingInfo], keep: Any) -> list[FilingInfo]:
    """The filings that pass keep(), or all of them if none does (a preference, not a filter)."""
    kept = [f for f in pool if keep(f)]
    return kept or pool


def choose(filings: list[FilingInfo], q: FilingQuery) -> list[FilingInfo]:
    """The company's filings that fit the query best; one unless ambiguous, none if the year
    asked for has no filing."""
    pool = filings
    if q.fiscal_year is not None:
        pool = [f for f in pool if f.fiscal_year == q.fiscal_year]
    if q.report_type is not None:
        pool = narrow(pool, lambda f: f.report_type == q.report_type)
    pool = narrow(pool, lambda f: f.quarter == q.quarter)  # no quarter asked: annual first
    if q.report_type is None:
        pool = narrow(pool, lambda f: f.report_type == "10-K")
    if q.fiscal_year is None and pool:
        latest = max((f.fiscal_year, f.quarter or 0) for f in pool)
        pool = [f for f in pool if (f.fiscal_year, f.quarter or 0) == latest]
    return sorted(pool, key=lambda f: f.doc_name)


Status = Literal["resolved", "ambiguous", "unresolved"]


@dataclass
class Resolution:
    status: Status
    query: FilingQuery | None  # what the LLM extracted
    filing: FilingInfo | None = None  # set when resolved
    candidates: list[FilingInfo] = field(default_factory=list)  # set when ambiguous
    input_tokens: int = 0  # the extraction call's usage
    output_tokens: int = 0
    cache_read_tokens: int = 0
    fetched: bool = False  # live.resolve_live fetched and ingested the filing from EDGAR now

    @property
    def message(self) -> str:
        if self.status == "resolved":
            assert self.filing is not None
            return f"routed to {self.filing.doc_name}"
        company = self.query.company if self.query else None
        if self.status == "ambiguous":
            names = ", ".join(c.doc_name for c in self.candidates)
            return f"the question matches several filings ({names}); pass a doc_name"
        if not company:
            return "the question names no company; pass a doc_name (see GET /filings)"
        return f"no ingested filing matches {company!r}; pass a doc_name (see GET /filings)"


def registrant_names(filings: list[FilingInfo]) -> dict[str, set[str]]:
    """Names live filings add to their company: the registrant name and the ticker."""
    names: dict[str, set[str]] = {}
    for f in filings:
        for name in (f.registrant, f.ticker):
            if name:
                names.setdefault(f.company, set()).add(normalize(name))
    return names


def route(q: FilingQuery, filings: list[FilingInfo]) -> Resolution:
    """Match an extracted query against the filings (deterministic; no API call)."""
    if not q.company:
        return Resolution("unresolved", q)
    by_company: dict[str, list[FilingInfo]] = {}
    for f in filings:
        by_company.setdefault(f.company, []).append(f)
    companies = match_companies(q.company, set(by_company), registrant_names(filings))
    if not companies:
        return Resolution("unresolved", q)
    candidates = []
    for company in companies:
        # a year with no filing leaves the company's filings as candidates, not a guess
        candidates += choose(by_company[company], q) or sorted(
            by_company[company], key=lambda f: f.doc_name
        )
    if len(candidates) == 1:
        return Resolution("resolved", q, filing=candidates[0])
    return Resolution("ambiguous", q, candidates=candidates)


def extract(question: str, llm: Any) -> tuple[FilingQuery, dict[str, int]]:
    """One structured-output call: what the question says about its filing, and token usage."""
    structured = llm.with_structured_output(FilingQuery, include_raw=True)
    messages = [SystemMessage(ROUTER_PROMPT), HumanMessage(question)]
    with obs.span(obs.ROUTING_SPAN) as s:
        out = structured.invoke(messages)
        usage_meta = getattr(out["raw"], "usage_metadata", None)
        obs.record_llm_usage(s, get_settings().llm_model, usage_meta)
        obs.record_llm_io(s, messages, out["raw"])
    if out.get("parsing_error") is not None or out.get("parsed") is None:
        raise AnswerError(f"could not read the router's reply: {out.get('parsing_error')}")
    usage: dict[str, Any] = dict(usage_meta or {})
    return out["parsed"], {
        "input_tokens": usage.get("input_tokens", 0),
        "output_tokens": usage.get("output_tokens", 0),
        "cache_read_tokens": (usage.get("input_token_details") or {}).get("cache_read", 0),
    }


def resolve(question: str, llm: Any = None, filings: list[FilingInfo] | None = None) -> Resolution:
    """The filing a question is about. llm: a chat model to reuse (default: one from the
    settings); filings: the catalog to match against (default: the ingested filings)."""
    if llm is None:
        settings = get_settings()
        if not settings.llm_model:
            raise AnswerError("LLM_MODEL is not set. Add LLM_MODEL=<model name> to .env.")
        llm = ChatOpenAI(
            model=settings.llm_model, temperature=0, **settings.openai_client_options()
        )
    q, usage = extract(question, llm)
    resolution = route(q, catalog() if filings is None else filings)
    resolution.input_tokens = usage["input_tokens"]
    resolution.output_tokens = usage["output_tokens"]
    resolution.cache_read_tokens = usage["cache_read_tokens"]
    return resolution
