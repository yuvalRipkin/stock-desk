"""SEC EDGAR through edgartools: find a company's filings, read their sections, XBRL facts.

Every call to EDGAR goes through this module, and every result is a plain dataclass, so the rest
of the code (and the tests, from recorded responses) never touch edgartools objects. edgartools
does the HTTP: it sends EDGAR_IDENTITY as the User-Agent the SEC requires, stays under the SEC's
rate limit, and caches responses on disk (EDGAR_DATA_DIR, default ~/.edgar).

A filing's fiscal year and period come from the filing itself: its XBRL dei facts
(DocumentFiscalYearFocus, DocumentFiscalPeriodFocus) and its period of report. Nothing is
inferred from calendar dates. 8-Ks carry no fiscal period; they are found by date.
"""

import os
import re
from dataclasses import dataclass, field
from datetime import date
from functools import cache
from typing import Any

from stockdesk.answering import AnswerError
from stockdesk.config import get_settings
from stockdesk.xbrl_concepts import CONCEPTS

FORMS = ("10-K", "10-Q", "8-K")
SEARCH_DEPTH = 12  # filings of a form to look through for a fiscal period, newest first
FACT_PERIOD = re.compile(r"^\d{4}-(FY|Q[1-4])$")


class EdgarNotConfigured(AnswerError):
    """EDGAR_IDENTITY is not set: the SEC requires a name and email on every request."""


class EdgarNotFound(AnswerError):
    """No company, filing or fact matches."""


class UnknownConcept(EdgarNotFound):
    """Not a standard concept name (xbrl_concepts.CONCEPTS) and not an XBRL tag."""


class NotReported(EdgarNotFound):
    """A real concept the company does not report at all (e.g. cost of revenue for a bank)."""


CLOSEST_CONCEPTS = 5


# common financial abbreviations, spelled out the way the concepts' meanings put them
ABBREVIATIONS = {
    "pretax": "before tax",
    "cogs": "cost of revenue goods sold",
    "ppe": "property plant equipment",
    "pp&e": "property plant equipment",
    "sga": "selling general administrative",
    "sg&a": "selling general administrative",
    "eps": "earnings per share",
    "ar": "accounts receivable",
    "ap": "accounts payable",
    "da": "depreciation amortization",
    "d&a": "depreciation amortization",
    "fcf": "free cash flow",
    "r&d": "research development",
    "equity": "stockholders equity",
}


def _words(text: str) -> str:
    words = re.split(r"[\s_/,-]+", text.lower())
    return " ".join(ABBREVIATIONS.get(w, w) for w in words if w)


def closest_concepts(name: str, limit: int = CLOSEST_CONCEPTS) -> list[str]:
    """The standard concept names nearest to `name`, best first: fuzzy similarity to the name,
    or to its meaning with common abbreviations (pretax, COGS, PP&E, ...) spelled out."""
    from rapidfuzz import fuzz

    query = _words(name)

    def score(concept: str) -> tuple[float, float]:
        by_name = fuzz.ratio(query, _words(concept))
        by_meaning = fuzz.token_set_ratio(query, _words(f"{concept} {CONCEPTS[concept]}"))
        return max(by_name, by_meaning), by_name  # ties: the closer name first

    return sorted(CONCEPTS, key=lambda c: (tuple(-x for x in score(c)), c))[:limit]


def describe_concepts(names: list[str]) -> str:
    return "; ".join(f"{n} ({CONCEPTS[n]})" for n in names)


@dataclass(frozen=True)
class FilingRef:
    """One EDGAR filing's identity and the metadata routing needs, read from the filing."""

    ticker: str
    company: str  # as registered with the SEC, e.g. "Apple Inc."
    cik: int
    form: str  # 10-K, 10-Q, 8-K
    accession: str
    filing_date: str  # YYYY-MM-DD
    period_of_report: str | None  # YYYY-MM-DD
    fiscal_year: int | None  # dei:DocumentFiscalYearFocus; None for 8-Ks
    fiscal_period: str | None  # dei:DocumentFiscalPeriodFocus: FY, Q1, Q2, Q3; None for 8-Ks
    url: str  # the filing's main document on sec.gov

    @property
    def doc_name(self) -> str:
        """Unique and stable: AAPL_10Q_0000320193-25-000073."""
        return f"{self.ticker.upper()}_{self.form.replace('-', '')}_{self.accession}"


@dataclass(frozen=True)
class SectionText:
    name: str  # e.g. "Part I, Item 2 - Management's Discussion and Analysis"
    text: str


@dataclass(frozen=True)
class EdgarFiling:
    ref: FilingRef
    sections: list[SectionText] = field(default_factory=list)  # in document order


@dataclass(frozen=True)
class Fact:
    """One XBRL fact from the SEC's company facts."""

    ticker: str
    concept: str  # the tag used, e.g. us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax
    label: str
    value: float
    unit: str
    fiscal_year: int
    fiscal_period: str  # FY, Q1..Q4
    period_start: str | None
    period_end: str
    form: str
    accession: str
    filing_date: str


# --- edgartools setup ---------------------------------------------------------------------------


@cache
def _edgar() -> Any:
    """The edgar module, with the identity set. Imported lazily: it is slow to import, and only
    the open setting's live paths need it."""
    settings = get_settings()
    if not settings.edgar_identity:
        raise EdgarNotConfigured(
            'EDGAR_IDENTITY is not set: add EDGAR_IDENTITY="Your Name your@email" to .env '
            "(the SEC requires it on every request)"
        )
    if settings.edgar_data_dir:  # read by edgartools when it builds its HTTP cache
        os.environ.setdefault("EDGAR_LOCAL_DATA_DIR", settings.edgar_data_dir)
    # edgartools prompts on stdin for an identity it cannot find in the environment
    # (edgar.settings.get_identity); set it before the first import so it never can.
    os.environ["EDGAR_IDENTITY"] = settings.edgar_identity
    import edgar

    edgar.set_identity(settings.edgar_identity)
    return edgar


def _iso(value: Any) -> str | None:
    if value is None or value == "":
        return None
    return value.isoformat() if isinstance(value, date) else str(value)[:10]


# --- companies ----------------------------------------------------------------------------------


@cache
def company_tickers() -> list[tuple[str, str]]:
    """(ticker, company name) of every SEC registrant with a ticker; for routing by name."""
    frame = _edgar().get_company_tickers()
    return [
        (str(t).upper(), str(c)) for t, c in zip(frame["ticker"], frame["company"], strict=True)
    ]


# --- filings ------------------------------------------------------------------------------------


def _fiscal(filing: Any) -> tuple[int | None, str | None]:
    """The filing's dei fiscal year and period, from its XBRL; (None, None) without XBRL."""
    try:
        xbrl = filing.xbrl()
    except Exception:  # noqa: BLE001 - a filing without usable XBRL has no fiscal metadata
        return None, None
    info = getattr(xbrl, "entity_info", None) or {}
    year, period = info.get("fiscal_year"), info.get("fiscal_period")
    try:
        year = int(year) if year is not None else None
    except (TypeError, ValueError):
        year = None
    return year, (str(period).upper() if period else None)


def _ref(ticker: str, filing: Any, fiscal: tuple[int | None, str | None]) -> FilingRef:
    return FilingRef(
        ticker=ticker.upper(),
        company=str(filing.company),
        cik=int(filing.cik),
        form=str(filing.form),
        accession=str(filing.accession_no),
        filing_date=_iso(filing.filing_date) or "",
        period_of_report=_iso(getattr(filing, "period_of_report", None)),
        fiscal_year=fiscal[0],
        fiscal_period=fiscal[1],
        url=str(getattr(filing, "document", None) and filing.document.url or filing.url),
    )


def find_filing(
    ticker: str,
    form: str,
    fiscal_year: int | None = None,
    fiscal_period: str | None = None,
    on_date: str | None = None,
) -> FilingRef:
    """The newest filing of `form` that matches: its dei fiscal year and period (10-K, 10-Q),
    or the 8-K nearest on_date (else the newest one in fiscal_year's calendar year, else the
    newest). Raises EdgarNotFound."""
    if form not in FORMS:
        raise EdgarNotFound(f"form {form!r} is not supported; use one of {', '.join(FORMS)}")
    edgar = _edgar()
    try:
        company = edgar.Company(ticker)
    except Exception as e:  # noqa: BLE001 - edgartools raises several types for an unknown ticker
        raise EdgarNotFound(f"no SEC registrant with ticker {ticker!r}") from e
    filings = company.get_filings(form=form, amendments=False)
    if filings is None or len(filings) == 0:
        raise EdgarNotFound(f"{ticker} has no {form} filings on EDGAR")
    recent = [filings[i] for i in range(min(SEARCH_DEPTH, len(filings)))]
    if form == "8-K":
        return _ref(ticker, _pick_8k(recent, fiscal_year, on_date), (None, None))
    for filing in recent:
        fiscal = _fiscal(filing)
        if fiscal_year is not None and fiscal[0] != fiscal_year:
            continue
        if fiscal_period is not None and fiscal[1] != fiscal_period:
            continue
        return _ref(ticker, filing, fiscal)
    wanted = " ".join(str(x) for x in (fiscal_year, fiscal_period) if x is not None)
    raise EdgarNotFound(f"no {form} of {ticker} for fiscal {wanted} in its last {len(recent)}")


def ref_for_accession(ticker: str, accession: str) -> FilingRef:
    """A filing by accession number, with its fiscal metadata. Raises EdgarNotFound."""
    filing = _edgar().get_by_accession_number(accession)
    if filing is None:
        raise EdgarNotFound(f"accession {accession} not found")
    fiscal = (None, None) if str(filing.form) == "8-K" else _fiscal(filing)
    return _ref(ticker, filing, fiscal)


def list_filings(
    ticker: str, forms: tuple[str, ...] = ("10-K", "10-Q"), limit: int = 6
) -> list[FilingRef]:
    """A company's latest filings of these forms, newest first, without fiscal metadata (which
    needs each filing's XBRL): doc_name, period of report and filing date."""
    try:
        filings = _edgar().Company(ticker).get_filings(form=list(forms), amendments=False)
    except Exception as e:  # noqa: BLE001
        raise EdgarNotFound(f"no SEC registrant with ticker {ticker!r}") from e
    if filings is None:
        return []
    return [_ref(ticker, filings[i], (None, None)) for i in range(min(limit, len(filings)))]


def _pick_8k(filings: list[Any], year: int | None, on_date: str | None) -> Any:
    def day(f: Any) -> date:
        return date.fromisoformat(_iso(f.filing_date) or "1900-01-01")

    if on_date:
        target = date.fromisoformat(on_date)
        return min(filings, key=lambda f: abs((day(f) - target).days))
    in_year = [f for f in filings if year is None or day(f).year == year]
    if not in_year:
        raise EdgarNotFound(f"no 8-K filed in {year} among the latest {len(filings)}")
    return in_year[0]


PART_ITEM = re.compile(r"^part_(?P<part>iv|i{1,3})_item_(?P<item>\d+[a-z]?)$", re.I)
TEN_K_TITLES = {  # 10-K item -> title (items are numbered across parts)
    "1": "Business",
    "1A": "Risk Factors",
    "1B": "Unresolved Staff Comments",
    "1C": "Cybersecurity",
    "2": "Properties",
    "3": "Legal Proceedings",
    "4": "Mine Safety Disclosures",
    "5": "Market for Registrant's Common Equity",
    "7": "Management's Discussion and Analysis",
    "7A": "Quantitative and Qualitative Disclosures About Market Risk",
    "8": "Financial Statements and Supplementary Data",
    "9": "Changes in and Disagreements with Accountants",
    "9A": "Controls and Procedures",
    "9B": "Other Information",
    "9C": "Disclosure Regarding Foreign Jurisdictions that Prevent Inspections",
    "10": "Directors, Executive Officers and Corporate Governance",
    "11": "Executive Compensation",
    "12": "Security Ownership of Certain Beneficial Owners and Management",
    "13": "Certain Relationships and Related Transactions, and Director Independence",
    "14": "Principal Accountant Fees and Services",
    "15": "Exhibits and Financial Statement Schedules",
    "16": "Form 10-K Summary",
}
ITEM_TITLES = {  # 10-Q: (part, item) -> title
    ("I", "1"): "Financial Statements",
    ("I", "2"): "Management's Discussion and Analysis",
    ("I", "3"): "Quantitative and Qualitative Disclosures About Market Risk",
    ("I", "4"): "Controls and Procedures",
    ("II", "1"): "Legal Proceedings",
    ("II", "1A"): "Risk Factors",
    ("II", "2"): "Unregistered Sales of Equity Securities and Use of Proceeds",
    ("II", "3"): "Defaults Upon Senior Securities",
    ("II", "4"): "Mine Safety Disclosures",
    ("II", "5"): "Other Information",
    ("II", "6"): "Exhibits",
}


def section_label(section: Any, form: str = "10-Q") -> str:
    """A readable section name: edgartools' title when it has one, else "Part I, Item 2 -
    Management's Discussion and Analysis" from a part/item key (titles by form: a 10-K numbers
    its items across parts, a 10-Q restarts them in Part II), else the key in words."""
    title = str(getattr(section, "title", "") or "")
    name = str(getattr(section, "name", "") or "")
    if title and title != name and " " in title:
        return title
    m = PART_ITEM.match(name)
    if m:
        part, item = m["part"].upper(), m["item"].upper()
        label = f"Part {part}, Item {item}"
        known = TEN_K_TITLES.get(item) if form == "10-K" else ITEM_TITLES.get((part, item))
        return f"{label} - {known}" if known else label
    words = name.replace("_", " ").split()
    roman = {"i", "ii", "iii", "iv"}
    return " ".join(w.upper() if w.lower() in roman else w.capitalize() for w in words) or "Section"


def _section_texts(filing: Any) -> list[SectionText]:
    """The filing's sections, in document order, from edgartools' section detection; the whole
    text as one section if it finds none."""
    report = filing.obj()
    found = getattr(report, "sections", None) or {}
    ordered = list(found.values())  # edgartools lists sections in document order
    offsets = [getattr(s, "start_offset", 0) for s in ordered]
    if len(set(offsets)) == len(offsets):  # TOC-detected sections all have offset 0
        ordered.sort(key=lambda s: getattr(s, "start_offset", 0))
    out = []
    for section in ordered:
        text = (section.text() or "").strip()
        if text:
            form = str(getattr(filing, "form", "10-Q"))
            out.append(SectionText(name=section_label(section, form), text=text))
    if not out:
        text = (filing.text() or "").strip()
        if text:
            out.append(SectionText(name="Full document", text=text))
    return out


def load_filing(ref: FilingRef) -> EdgarFiling:
    """Download (or read from cache) a filing and extract its sections."""
    filing = _edgar().get_by_accession_number(ref.accession)
    if filing is None:
        raise EdgarNotFound(f"accession {ref.accession} not found")
    return EdgarFiling(ref=ref, sections=_section_texts(filing))


# --- XBRL facts ---------------------------------------------------------------------------------


QUARTER_DAYS = (80, 100)  # a fiscal quarter's duration, allowing 13- and 14-week quarters
YEAR_DAYS = (350, 380)


def pick_fact(facts: list[Any], period: str | None) -> Any:
    """The fact for the period itself among a fiscal period's facts. A 10-Q tags a quarter's
    3-month and year-to-date figures, this year's and last year's, all with the same fiscal
    period; a 10-K tags prior years with its own fiscal year. So: prefer the duration that fits
    the period (a quarter for Qn, a year for FY; instants have none), then the latest period
    end, then the latest filing."""
    if not facts:
        return None
    if period is not None:
        days = QUARTER_DAYS if "Q" in period else YEAR_DAYS

        def fits(f: Any) -> bool:
            if f.period_start is None:  # an instant (a balance sheet item) fits any period
                return True
            length = (f.period_end - f.period_start).days
            return bool(days[0] <= length <= days[1])

        facts = [f for f in facts if fits(f)] or facts
    return max(facts, key=lambda f: (f.period_end, f.filing_date))


def get_fact(ticker: str, concept: str, period: str | None = None, explain: bool = False) -> Fact:
    """An XBRL fact from the SEC's company facts: a standard concept name ("revenue",
    "net_income", "total_assets", "operating_cash_flow", ...) or a tag ("us-gaap:Revenues"),
    for a period "YYYY-FY" / "YYYY-Q1".."YYYY-Q4" (fiscal), or the latest. Raises EdgarNotFound.

    explain (the live tools): an unknown name raises UnknownConcept naming the closest valid
    ones, a concept the company never reports raises NotReported, and one reported but not for
    the period says which periods it has. Without it (experiment 026's config, kept as it ran),
    every miss is a plain EdgarNotFound."""
    if period is not None and not FACT_PERIOD.match(period):
        raise EdgarNotFound(f"period {period!r}: use YYYY-FY or YYYY-Q1..Q4, e.g. 2024-FY")
    if explain and ":" not in concept and concept not in CONCEPTS:
        raise UnknownConcept(
            f"unknown concept {concept!r}. Closest standard names: "
            f"{describe_concepts(closest_concepts(concept))}. Use one of these, or an XBRL tag "
            "such as us-gaap:LongTermDebt."
        )
    edgar = _edgar()
    try:
        facts = edgar.Company(ticker).get_facts()
    except Exception as e:  # noqa: BLE001
        raise EdgarNotFound(f"no XBRL company facts for {ticker!r}") from e
    if facts is None:
        raise EdgarNotFound(f"no XBRL company facts for {ticker!r}")
    facts._suppress_warnings = True  # edgartools warns on a miss; the tool reply says it
    tag = concept
    if ":" not in concept:  # a standard concept: edgartools maps it to the tag the company uses
        meta = facts.get_concept(concept, period=period, return_metadata=True)
        tag = (meta.get("tag_used") if isinstance(meta, dict) else None) or concept
    query = facts.query().by_concept(tag, exact=True)
    if period is not None:
        year, fp = period.split("-")
        query = query.by_fiscal_year(int(year)).by_fiscal_period(fp)
    fact = pick_fact([f for f in query.execute() if f.numeric_value is not None], period)
    if fact is None and explain:
        everything = [
            f
            for f in facts.query().by_concept(tag, exact=True).execute()
            if f.numeric_value is not None
        ]
        if not everything:
            meaning = f" ({CONCEPTS[concept]})" if concept in CONCEPTS else ""
            raise NotReported(
                f"{ticker.upper()} does not report {concept}{meaning} in its XBRL facts (a bank "
                "has no cost of revenue, for example). Search the filing's text for it instead."
            )
        periods = sorted({f"{f.fiscal_year}-{f.fiscal_period}" for f in everything})[-6:]
        raise EdgarNotFound(
            f"{ticker.upper()} reports {concept}, but not for {period}; its latest periods: "
            f"{', '.join(periods)}"
        )
    if fact is None:
        when = f" for {period}" if period else ""
        raise EdgarNotFound(f"no XBRL fact {concept!r}{when} for {ticker}")
    return Fact(
        ticker=ticker.upper(),
        concept=str(fact.concept),
        label=str(fact.label),
        value=float(fact.numeric_value),
        unit=str(fact.unit),
        fiscal_year=int(fact.fiscal_year),
        fiscal_period=str(fact.fiscal_period),
        period_start=_iso(fact.period_start),
        period_end=_iso(fact.period_end) or "",
        form=str(fact.form_type),
        accession=str(fact.accession),
        filing_date=_iso(fact.filing_date) or "",
    )
