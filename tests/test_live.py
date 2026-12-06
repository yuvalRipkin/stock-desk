"""Live filings in the open setting: routing over EDGAR rows, live.resolve_live, the agent's
live tools, and how live filings are cited and credited. Recorded EDGAR responses
(tests/edgar_fakes.py); no network."""

import pytest
from edgar_fakes import FACTS
from langchain_core.documents import Document

from stockdesk import live, routing
from stockdesk.agent import graph
from stockdesk.api import display
from stockdesk.edgar_source import EdgarNotFound
from stockdesk.routing import FilingQuery

# --- routing over live filings --------------------------------------------------------------------


def edgar_row(**over):
    row = {
        "doc_name": "AAPL_10Q_0000320193-26-000020",
        "source": "edgar",
        "ticker": "AAPL",
        "company": "Apple Inc.",
        "form": "10-Q",
        "fiscal_year": 2026,
        "fiscal_period": "Q3",
        "period_of_report": "2026-06-27",
        "filing_date": "2026-07-31",
    }
    return row | over


def test_edgar_rows_route_by_their_fiscal_metadata():
    info = routing.edgar_info(edgar_row())
    assert info is not None
    assert (info.company, info.fiscal_year, info.quarter, info.report_type) == (
        "AAPL",
        2026,
        3,
        "10-Q",
    )
    q = FilingQuery(company="Apple", fiscal_year=2026, quarter=3, report_type=None)
    assert routing.route(q, [info]).filing == info
    # a FinanceBench company's live filing files under its FinanceBench key
    amex = routing.edgar_info(
        edgar_row(
            doc_name="AXP_10K_x",
            ticker="AXP",
            form="10-K",
            company="AMERICAN EXPRESS CO",
            fiscal_period="FY",
        )
    )
    assert amex is not None and amex.company == "AMERICANEXPRESS"


def test_catalog_mixes_financebench_and_edgar(monkeypatch):
    rows = [{"doc_name": "AMD_2022_10K", "source": "financebench"}, edgar_row()]
    monkeypatch.setattr(routing, "list_filings", lambda: rows)
    assert [(f.doc_name, f.source) for f in routing.catalog()] == [
        ("AMD_2022_10K", "financebench"),
        ("AAPL_10Q_0000320193-26-000020", "edgar"),
    ]


def test_ticker_for(edgar):
    assert live.ticker_for("Apple") == "AAPL"
    assert live.ticker_for("Microsoft Corporation") == "MSFT"
    assert live.ticker_for("Amazon") == "AMZN"  # the SEC lists "AMAZON COM INC"
    assert live.ticker_for("AMEX") == "AXP"  # a FinanceBench alias
    assert live.ticker_for("nvda") == "NVDA"
    assert live.ticker_for("Alphabet") == "GOOGL"  # the main share class comes first
    assert live.ticker_for("Initech") is None


@pytest.fixture
def live_on(monkeypatch, edgar):
    settings = live.get_settings().model_copy(update={"edgar_identity": "Test test@example.com"})
    monkeypatch.setattr(live, "get_settings", lambda: settings)
    ingested: list[str] = []
    monkeypatch.setattr(
        live.edgar_ingest,
        "fetch_and_ingest",
        lambda ref, force=False: ingested.append(ref.doc_name) or True,
    )
    return ingested


def resolve_with(monkeypatch, q: FilingQuery, rows: list[dict]):
    monkeypatch.setattr(routing, "list_filings", lambda: rows)
    monkeypatch.setattr(
        routing,
        "extract",
        lambda question, llm: (q, {"input_tokens": 5, "output_tokens": 1, "cache_read_tokens": 0}),
    )
    return live.resolve_live("question", llm=object())


def test_resolve_live_fetches_a_company_not_ingested(monkeypatch, live_on):
    q = FilingQuery(company="Apple", fiscal_year=None, quarter=None, report_type="10-Q")
    r = resolve_with(monkeypatch, q, [{"doc_name": "AMD_2022_10K"}])
    assert r.status == "resolved" and r.fetched and r.filing is not None
    assert (r.filing.doc_name, r.filing.quarter, r.filing.source) == (
        "AAPL_10Q_0000320193-26-000020",
        3,
        "edgar",
    )
    assert live_on == ["AAPL_10Q_0000320193-26-000020"] and r.input_tokens == 5


def test_resolve_live_keeps_an_exact_ingested_match(monkeypatch, live_on):
    q = FilingQuery(company="AMD", fiscal_year=2022, quarter=None, report_type=None)
    r = resolve_with(monkeypatch, q, [{"doc_name": "AMD_2022_10K"}])
    assert r.filing is not None and r.filing.doc_name == "AMD_2022_10K" and not r.fetched
    assert live_on == []


def test_resolve_live_is_offline_without_identity(monkeypatch, edgar):
    q = FilingQuery(company="Apple", fiscal_year=None, quarter=None, report_type="10-Q")
    assert resolve_with(monkeypatch, q, [{"doc_name": "AMD_2022_10K"}]).status == "unresolved"


def test_resolve_live_falls_back_when_edgar_has_no_such_filing(monkeypatch, live_on):
    q = FilingQuery(company="Apple", fiscal_year=2019, quarter=1, report_type="10-Q")
    r = resolve_with(monkeypatch, q, [{"doc_name": "AMD_2022_10K"}])
    assert r.status == "unresolved" and live_on == []


def test_wanted_form():
    assert live.wanted_form(
        FilingQuery(company="x", fiscal_year=None, quarter=2, report_type=None)
    ) == ("10-Q", "Q2")
    assert live.wanted_form(
        FilingQuery(company="x", fiscal_year=None, quarter=None, report_type=None)
    ) == ("10-K", "FY")
    assert live.wanted_form(
        FilingQuery(company="x", fiscal_year=None, quarter=None, report_type="earnings")
    ) == ("8-K", None)


# --- the agent's live tools and display -----------------------------------------------------------


def test_financial_facts_reply_names_tag_period_and_filing(edgar):
    reply = live.financial_facts("AAPL", "revenue", FACTS["revenue"]["period"])
    assert reply.startswith("XBRL fact: ")
    assert FACTS["revenue"]["tag_used"] in reply and "million" in reply and "10-Q filed" in reply


def test_agent_fact_tool_turns_errors_into_replies(monkeypatch):
    def missing(t, c, p):
        raise EdgarNotFound("no XBRL fact")

    monkeypatch.setattr(live, "financial_facts", missing)
    call = {
        "name": "get_financial_facts",
        "args": {"ticker": "AAPL", "concept": "x", "period": None},
    }
    reply, record, _, _ = graph.run_tool(call, None, open_setting=True)
    assert reply == "Error: no XBRL fact" and record.result == reply
    reply, _, _, _ = graph.run_tool(call, "DOC", open_setting=False)  # not in the given setting
    assert reply.startswith("Error: unknown tool 'get_financial_facts'")


def test_agent_search_ingests_a_listed_live_filing_first(monkeypatch):
    ingested = []
    state = {"stored": False}

    def search(query, doc_name):
        if not state["stored"]:
            raise graph.FilingNotFound(doc_name)
        return "text", [Document(page_content="t", metadata={"doc_name": doc_name, "page": 0})], {}

    def ensure(doc):
        ingested.append(doc)
        state["stored"] = True
        return True

    monkeypatch.setattr(graph, "search_filings", search)
    monkeypatch.setattr(live, "ensure_ingested", ensure)
    call = {
        "name": "search_filings",
        "args": {"query": "q", "doc_name": "AAPL_10Q_0000320193-26-000020"},
    }
    reply, record, docs, _ = graph.run_tool(call, None, open_setting=True)
    assert ingested == ["AAPL_10Q_0000320193-26-000020"] and record.pages == [0]


def test_edgar_citations_link_to_their_section():
    cites = display.citations(
        "Revenue grew (page 3).", "AAPL_10Q_x", [3], {3: "Part I, Item 2 - MD&A"}
    )
    [c] = cites
    assert (c.label, c.url) == ("Part I, Item 2 - MD&A", "/filings/AAPL_10Q_x/pages/3")


def test_xbrl_figures_are_credited_to_xbrl():
    call = graph.ToolCall(
        "get_financial_facts",
        {"ticker": "AAPL", "concept": "revenue"},
        [],
        result="XBRL fact: Revenue = 109,417,000,000 USD (109,417.0 million)",
    )
    result = graph.AgentResult(
        answer="Revenue was $109.4 billion.\nAnswer: $109,417 million",
        docs=[],
        queries=[],
        tool_calls=[call],
        steps=1,
        llm_calls=2,
        input_tokens=1,
        output_tokens=1,
        cache_read_tokens=0,
        llm_usage=[],
        context_chars=0,
        timing={},
    )
    sources = display.sources("q", result)
    assert {(s.figure, s.source) for s in sources} == {
        ("$109.4 billion", "xbrl"),
        ("$109,417 million", "xbrl"),
    }
    assert sources[0].detail == "get_financial_facts(AAPL, revenue)"


def test_page_view_escapes_text():
    html = display.page_html(
        "AAPL_10Q_x", 3, "<script>x</script>", "Item 2", {"url": "javascript:x"}
    )
    assert "<script>x" not in html and "&lt;script&gt;" in html and "javascript:" not in html


def test_context_names_the_section_only_for_live_filings():
    from stockdesk.answering import build_context

    fb = Document(page_content="t", metadata={"doc_name": "AMD_2022_10K", "page": 4})
    edgar_doc = Document(
        page_content="t", metadata={"doc_name": "A", "page": 0, "section": "Item 2"}
    )
    assert build_context([fb]) == "[page 4]\nt"  # FinanceBench context unchanged
    assert build_context([edgar_doc]) == "[page 0] (Item 2)\nt"


def test_the_edgar_fetch_is_a_span_of_the_trace(monkeypatch, live_on):
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from stockdesk import observability as obs

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(obs, "_provider", provider)
    q = FilingQuery(company="Apple", fiscal_year=None, quarter=None, report_type="10-Q")
    resolve_with(monkeypatch, q, [{"doc_name": "AMD_2022_10K"}])
    [span] = [s for s in exporter.get_finished_spans() if s.name == obs.EDGAR_SPAN]
    assert span.attributes["openinference.span.kind"] == "TOOL"
    assert span.attributes["stockdesk.doc_name"] == "AAPL_10Q_0000320193-26-000020"
    assert span.attributes["stockdesk.fetched"] is True


def test_live_filings_describe_their_dates():
    info = routing.edgar_info(edgar_row())
    assert info is not None
    assert info.describe() == (
        "AAPL_10Q_0000320193-26-000020: Apple Inc., 10-Q, fiscal 2026 Q3, "
        "period ended 2026-06-27, filed 2026-07-31"
    )
    fb = routing.parse_doc_name("AMD_2022_10K")
    assert fb is not None and fb.describe() == "AMD_2022_10K: AMD, 10-K, fiscal 2022"


# --- AGENT_XBRL: get_financial_facts bound to a given filing (experiment 026) -----------------


def test_xbrl_config_binds_the_facts_tool_to_the_filing(monkeypatch):
    calls = []
    monkeypatch.setattr(live, "filing_facts_binding", lambda doc: ("AMD", "2022-FY"))

    def fake_facts(t, c, p, explain=True):
        assert explain is False  # 026's config keeps its plain errors
        calls.append((t, c, p))
        return f"XBRL fact: {c} {p}"

    monkeypatch.setattr(live, "financial_facts", fake_facts)
    own = {"name": "get_financial_facts", "args": {"concept": "inventory", "period": None}}
    reply, record, _, _ = graph.run_tool(own, "AMD_2022_10K", xbrl=True)
    assert reply == "XBRL fact: inventory 2022-FY" and record.result == reply
    prior = {"name": "get_financial_facts", "args": {"concept": "revenue", "period": "2021-FY"}}
    graph.run_tool(prior, "AMD_2022_10K", xbrl=True)
    assert calls == [("AMD", "inventory", "2022-FY"), ("AMD", "revenue", "2021-FY")]
    # without AGENT_XBRL the given setting is 016's: the tool does not exist
    reply, _, _, _ = graph.run_tool(own, "AMD_2022_10K")
    assert reply == "Error: unknown tool 'get_financial_facts'; use search_filings or calculate."


def test_xbrl_errors_are_replies(monkeypatch):
    def missing(doc):
        raise EdgarNotFound("no SEC ticker found for Initech")

    monkeypatch.setattr(live, "filing_facts_binding", missing)
    call = {"name": "get_financial_facts", "args": {"concept": "revenue", "period": None}}
    assert graph.run_tool(call, "INITECH_2022_10K", xbrl=True)[0] == (
        "Error: no SEC ticker found for Initech"
    )


def test_filing_binding_uses_the_filing_fiscal_period(monkeypatch, edgar):
    live.filing_facts_binding.cache_clear()
    monkeypatch.setattr(routing, "list_filings", lambda: [{"doc_name": "AMERICANEXPRESS_2022_10K"}])
    monkeypatch.setattr(live, "ticker_for", lambda name, known=None: "AXP")
    assert live.filing_facts_binding("AMERICANEXPRESS_2022_10K") == ("AXP", "2022-FY")
    live.filing_facts_binding.cache_clear()


def test_xbrl_prompt_is_016_plus_the_tool_and_sources():
    from stockdesk.prompts import AGENT_PROMPT, AGENT_PROMPT_XBRL

    assert "get_financial_facts(concept, period)" in AGENT_PROMPT_XBRL
    assert "(XBRL: <concept>, <period>)" in AGENT_PROMPT_XBRL
    assert "get_financial_facts" not in AGENT_PROMPT
    assert [t["function"]["name"] for t in graph.XBRL_TOOLS] == [
        "search_filings",
        "calculate",
        "get_financial_facts",
    ]
