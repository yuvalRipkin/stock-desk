"""Tests for document routing: doc_name parsing, company matching, filing choice, and resolve()
with a fake structured-output model. No network, no DB."""

import pytest
from langchain_core.messages import AIMessage

from stockdesk import routing
from stockdesk.answering import AnswerError
from stockdesk.routing import FilingQuery, parse_doc_name

DOCS = [
    "3M_2018_10K",
    "3M_2022_10K",
    "3M_2023Q2_10Q",
    "AMD_2015_10K",
    "AMD_2022_10K",
    "AMERICANEXPRESS_2022_10K",
    "AMERICANWATERWORKS_2021_10K",
    "AMERICANWATERWORKS_2022_10K",
    "AMCOR_2022_8K_dated-2022-07-01",
    "AMCOR_2023_10K",
    "AMCOR_2023Q2_10Q",
    "AMCOR_2023Q4_EARNINGS",
    "JOHNSON_JOHNSON_2023Q2_EARNINGS",
    "JOHNSON_JOHNSON_2023_8K_dated-2023-08-30",
    "PEPSICO_2023_8K_dated-2023-05-05",
    "PEPSICO_2023_8K_dated-2023-05-30",
    "Pfizer_2023Q2_10Q",
    "PFIZER_2021_10K",
    "BLOCK_2020_10K",
]
FILINGS = [f for f in map(parse_doc_name, DOCS) if f is not None]


def query(company=None, year=None, quarter=None, report_type=None) -> FilingQuery:
    return FilingQuery(company=company, fiscal_year=year, quarter=quarter, report_type=report_type)


def routed(q: FilingQuery) -> str | list[str] | None:
    """The doc_name routed to, the candidates' doc_names, or None if unresolved."""
    r = routing.route(q, FILINGS)
    if r.status == "resolved":
        assert r.filing is not None
        return r.filing.doc_name
    return [c.doc_name for c in r.candidates] if r.status == "ambiguous" else None


def test_parse_doc_name():
    f = parse_doc_name("AMCOR_2022_8K_dated-2022-07-01")
    assert f is not None
    assert (f.company, f.fiscal_year, f.quarter, f.report_type, f.date) == (
        "AMCOR",
        2022,
        None,
        "8-K",
        "2022-07-01",
    )
    q = parse_doc_name("Pfizer_2023Q2_10Q")
    assert q is not None and (q.company, q.quarter, q.report_type) == ("PFIZER", 2, "10-Q")
    e = parse_doc_name("JOHNSON_JOHNSON_2022Q4_EARNINGS")
    assert e is not None and (e.company, e.report_type) == ("JOHNSON_JOHNSON", "earnings")
    assert parse_doc_name("FOOTLOCKER_2022_8K_dated_2022-08-19") is not None
    assert parse_doc_name("not_a_filing") is None


def test_describe_uses_the_display_name():
    f = parse_doc_name("JOHNSON_JOHNSON_2023Q2_EARNINGS")
    assert f is not None
    assert f.describe() == (
        "JOHNSON_JOHNSON_2023Q2_EARNINGS: Johnson & Johnson, earnings, fiscal 2023 Q2"
    )


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("AMD", ["AMD"]),
        ("Advanced Micro Devices, Inc.", ["AMD"]),
        ("American Express'", ["AMERICANEXPRESS"]),
        ("AMEX", ["AMERICANEXPRESS"]),
        ("AXP", ["AMERICANEXPRESS"]),
        ("JnJ", ["JOHNSON_JOHNSON"]),  # normalizes to the ticker JNJ
        ("Johnson and Johnson", ["JOHNSON_JOHNSON"]),
        ("Square", ["BLOCK"]),
        ("The Coca-Cola Company", []),  # no Coca-Cola filing in this catalog
        ("American Water", ["AMERICANWATERWORKS"]),
        ("American", ["AMERICANEXPRESS", "AMERICANWATERWORKS"]),  # ambiguous
        ("Pfizer Inc.", ["PFIZER"]),
        ("Amcorr", ["AMCOR"]),  # typo, fuzzy
        ("MMM", ["3M"]),
        ("BA", []),  # a ticker of a company with no filing here
        ("", []),
    ],
)
def test_match_companies(name, expected):
    companies = {f.company for f in FILINGS}
    assert routing.match_companies(name, companies) == expected


def test_short_names_match_exactly_or_not_at_all():
    assert routing.match_companies("AM", {"AMD", "AMCOR"}) == []


def test_route_by_year_and_type():
    assert routed(query("AMD", 2022)) == "AMD_2022_10K"
    assert routed(query("AMD", 2015)) == "AMD_2015_10K"
    assert routed(query("3M", 2023, quarter=2)) == "3M_2023Q2_10Q"
    assert routed(query("3M", 2023, report_type="10-Q")) == "3M_2023Q2_10Q"
    assert routed(query("Amcor", 2023, quarter=4)) == "AMCOR_2023Q4_EARNINGS"
    assert routed(query("Amcor", 2023, report_type="earnings")) == "AMCOR_2023Q4_EARNINGS"
    assert routed(query("Amcor", 2022, report_type="8-K")) == "AMCOR_2022_8K_dated-2022-07-01"


def test_route_prefers_the_10k_without_a_type():
    assert routed(query("Amcor", 2023)) == "AMCOR_2023_10K"


def test_route_takes_the_latest_year_without_one():
    assert routed(query("3M")) == "3M_2022_10K"  # latest annual report
    assert routed(query("3M", report_type="10-Q")) == "3M_2023Q2_10Q"


def test_route_falls_back_when_the_type_does_not_exist():
    # J&J has no 10-Q for 2023 Q2, but has its Q2 earnings release
    assert routed(query("JnJ", 2023, quarter=2, report_type="10-Q")) == (
        "JOHNSON_JOHNSON_2023Q2_EARNINGS"
    )


def test_route_is_ambiguous_on_ties():
    assert routed(query("PepsiCo", 2023, report_type="8-K")) == [
        "PEPSICO_2023_8K_dated-2023-05-05",
        "PEPSICO_2023_8K_dated-2023-05-30",
    ]
    assert routed(query("American", 2022)) == [
        "AMERICANEXPRESS_2022_10K",
        "AMERICANWATERWORKS_2022_10K",
    ]


def test_route_lists_the_company_when_its_year_is_missing():
    assert routed(query("AMD", 2019)) == ["AMD_2015_10K", "AMD_2022_10K"]


def test_route_unresolved():
    assert routed(query(None, 2022)) is None
    assert routed(query("Nonexistent Corp", 2022)) is None
    r = routing.route(query("Nonexistent Corp"), FILINGS)
    assert "Nonexistent Corp" in r.message


class FakeStructured:
    """llm.with_structured_output(...): returns the scripted parse with a raw reply."""

    def __init__(self, parsed: FilingQuery | None, error: Exception | None = None):
        self.parsed, self.error = parsed, error
        self.calls: list = []

    def with_structured_output(self, schema, include_raw=False):
        assert schema is FilingQuery and include_raw
        return self

    def invoke(self, messages):
        self.calls.append(messages)
        raw = AIMessage(
            content="{}",
            usage_metadata={
                "input_tokens": 300,
                "output_tokens": 20,
                "total_tokens": 320,
                "input_token_details": {"cache_read": 100},
            },
        )
        return {"raw": raw, "parsed": self.parsed, "parsing_error": self.error}


def test_resolve_extracts_then_routes():
    llm = FakeStructured(query("AMD", 2022))
    r = routing.resolve("What drove AMD's FY22 revenue change?", llm=llm, filings=FILINGS)
    assert r.status == "resolved" and r.filing is not None
    assert r.filing.doc_name == "AMD_2022_10K"
    assert (r.input_tokens, r.output_tokens, r.cache_read_tokens) == (300, 20, 100)
    assert llm.calls[0][-1].content == "What drove AMD's FY22 revenue change?"


def test_resolve_raises_on_an_unreadable_reply():
    with pytest.raises(AnswerError):
        routing.resolve("q", llm=FakeStructured(None, ValueError("bad")), filings=FILINGS)


def test_catalog_skips_unparseable_doc_names(monkeypatch):
    rows = [{"doc_name": "AMD_2022_10K"}, {"doc_name": "custom_upload"}]
    monkeypatch.setattr(routing, "list_filings", lambda: rows)
    assert [f.doc_name for f in routing.catalog()] == ["AMD_2022_10K"]


def test_cli_routes_without_doc(monkeypatch, capsys):
    from stockdesk import ask, rag

    filing = parse_doc_name("AMD_2022_10K")
    from stockdesk import live

    monkeypatch.setattr(
        live, "resolve_live", lambda q: routing.Resolution("resolved", None, filing=filing)
    )
    seen = []

    def fake_answer(question, doc_name, k):
        seen.append(doc_name)
        return rag.RagResult(answer="Answer: 1", docs=[])

    monkeypatch.setattr(rag, "answer", fake_answer)
    assert ask.main(["What was AMD's FY2022 revenue?"]) == 0
    assert seen == ["AMD_2022_10K"]
    assert "Routed to AMD_2022_10K: AMD, 10-K, fiscal 2022" in capsys.readouterr().out


def test_cli_lists_candidates_when_ambiguous(monkeypatch, capsys):
    from stockdesk import ask

    candidates = [f for f in FILINGS if f.company == "PEPSICO"]
    from stockdesk import live

    monkeypatch.setattr(
        live,
        "resolve_live",
        lambda q: routing.Resolution("ambiguous", None, candidates=candidates),
    )
    assert ask.main(["What did PepsiCo's 8-K say?"]) == 1
    err = capsys.readouterr().err
    assert "PEPSICO_2023_8K_dated-2023-05-05" in err and "PEPSICO_2023_8K_dated-2023-05-30" in err
