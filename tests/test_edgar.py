"""Live SEC filings: the edgartools wrapper and EDGAR ingestion, on recorded responses replayed
through fake edgartools objects (tests/edgar_fakes.py). No network."""

from datetime import date
from types import SimpleNamespace

import pytest
from edgar_fakes import FACTS, FakeSection

from stockdesk import edgar_source
from stockdesk.edgar_source import EdgarFiling, EdgarNotFound, FilingRef, SectionText
from stockdesk.ingestion import edgar as edgar_ingest

# --- the wrapper --------------------------------------------------------------------------------


def test_find_filing_reads_the_filings_own_fiscal_metadata(edgar):
    ref = edgar_source.find_filing("AAPL", "10-Q")
    assert (ref.fiscal_year, ref.fiscal_period) == (2026, "Q3")  # dei, not the calendar
    assert ref.period_of_report == "2026-06-27" and ref.filing_date == "2026-07-31"
    assert ref.doc_name == "AAPL_10Q_0000320193-26-000020"
    assert ref.url.startswith("https://www.sec.gov/Archives/")
    older = edgar_source.find_filing("AAPL", "10-Q", 2026, "Q2")
    assert older.accession == "0000320193-26-000010"
    with pytest.raises(EdgarNotFound):
        edgar_source.find_filing("AAPL", "10-Q", 2019, "Q1")
    with pytest.raises(EdgarNotFound):
        edgar_source.find_filing("NOPE", "10-K")


def test_find_8k_by_date(edgar):
    ref = edgar_source.find_filing("AAPL", "8-K", on_date="2026-08-02")
    assert ref.filing_date == "2026-07-31" and ref.fiscal_year is None
    assert edgar_source.find_filing("AAPL", "8-K").filing_date == "2026-10-30"


def test_sections_in_document_order_with_readable_names(edgar):
    filing = edgar_source.load_filing(edgar_source.find_filing("AAPL", "10-Q"))
    names = [s.name for s in filing.sections]
    assert names[:2] == [
        "Part I, Item 1 - Financial Statements",
        "Part I, Item 2 - Management's Discussion and Analysis",
    ]
    assert "Part II, Item 1A - Risk Factors" in names
    assert filing.sections[0].text.startswith("Item 1.")


def test_quarter_fact_is_the_three_months_not_year_to_date(edgar):
    period = FACTS["revenue"]["period"]
    fact = edgar_source.get_fact("AAPL", "revenue", period)
    days = (date.fromisoformat(fact.period_end) - date.fromisoformat(fact.period_start)).days
    assert 80 <= days <= 100  # the recording also holds the 9-month and last year's facts
    assert fact.period_end == max(f["period_end"] for f in FACTS["revenue"]["facts"])
    assert fact.concept == FACTS["revenue"]["tag_used"]


def test_annual_fact_is_the_fiscal_year_itself_not_a_comparative(edgar):
    fact = edgar_source.get_fact("AAPL", "net_income", FACTS["net_income"]["period"])
    assert fact.period_end == max(f["period_end"] for f in FACTS["net_income"]["facts"])


def test_fact_errors(edgar):
    with pytest.raises(EdgarNotFound, match="period"):
        edgar_source.get_fact("AAPL", "revenue", "Q3 2026")
    with pytest.raises(EdgarNotFound):
        edgar_source.get_fact("AAPL", "us-gaap:NoSuchTag", None)


def test_identity_is_required(monkeypatch):
    edgar_source._edgar.cache_clear()
    with pytest.raises(edgar_source.EdgarNotConfigured):
        edgar_source._edgar()


# --- ingestion ----------------------------------------------------------------------------------


def test_split_section_keeps_parts_under_the_limit():
    text = "\n\n".join(["para " * 50] * 10) + "\n\n" + "x" * 2500
    parts = edgar_ingest.split_section(text, limit=1000)
    assert all(len(p) <= 1000 for p in parts)
    assert "".join(parts).replace("\n", "").replace(" ", "") == text.replace("\n", "").replace(
        " ", ""
    )
    assert edgar_ingest.split_section("") == []


def test_ingest_writes_parts_with_sections_and_chunks_in_one_call(monkeypatch):
    ref = FilingRef(
        "AAPL",
        "Apple Inc.",
        320193,
        "10-Q",
        "0000320193-26-000020",
        "2026-07-31",
        "2026-06-27",
        2026,
        "Q3",
        "https://www.sec.gov/x.htm",
    )
    filing = EdgarFiling(ref, [SectionText("Item 1", "a " * 4000), SectionText("Item 2", "b")])
    writes = []

    class FakeEmbeddings:
        def embed_documents(self, texts):
            return [[0.0] for _ in texts]

    monkeypatch.setattr(
        edgar_ingest, "get_store", lambda: SimpleNamespace(embeddings=FakeEmbeddings())
    )
    monkeypatch.setattr(edgar_ingest, "write_edgar_filing", lambda *a: writes.append(a))
    parts, chunks = edgar_ingest.ingest(filing)

    [(table, meta, pages, chunk_docs, ids, vectors)] = writes
    assert meta["doc_name"] == ref.doc_name and meta["fiscal_period"] == "Q3"
    assert [(s, o) for s, o, _ in pages] == [("Item 1", 0), ("Item 1", 0), ("Item 2", 1)]
    assert parts == 3 and chunks == len(chunk_docs) == len(ids) == len(vectors)
    assert {c.metadata["page"] for c in chunk_docs} == {0, 1, 2}


def test_fetch_and_ingest_is_skipped_when_already_stored(monkeypatch):
    ref = edgar_source.FilingRef("AAPL", "Apple", 1, "10-Q", "a", "", None, 2026, "Q3", "")
    monkeypatch.setattr(edgar_ingest, "read_filing", lambda doc: {"doc_name": doc})
    monkeypatch.setattr(edgar_ingest.edgar_source, "load_filing", lambda r: pytest.fail("fetched"))
    assert edgar_ingest.fetch_and_ingest(ref) is False


def test_sections_sort_by_offset_only_when_offsets_differ():
    rows = [
        {"name": "part_ii_item_1", "title": "", "start_offset": 900, "text": "later"},
        {"name": "part_i_item_1", "title": "", "start_offset": 10, "text": "first"},
    ]
    filing = SimpleNamespace(
        obj=lambda: SimpleNamespace(sections={r["name"]: FakeSection(r) for r in rows}),
        text=lambda: "",
    )
    assert [s.text for s in edgar_source._section_texts(filing)] == ["first", "later"]
    empty = SimpleNamespace(obj=lambda: SimpleNamespace(sections={}), text=lambda: "all of it")
    assert [(s.name, s.text) for s in edgar_source._section_texts(empty)] == [
        ("Full document", "all of it")
    ]


@pytest.mark.parametrize(
    ("name", "form", "label"),
    [
        ("part_i_item_2", "10-Q", "Part I, Item 2 - Management's Discussion and Analysis"),
        ("part_ii_item_7", "10-K", "Part II, Item 7 - Management's Discussion and Analysis"),
        ("part_i_item_1", "10-K", "Part I, Item 1 - Business"),
        (
            "part_iii_item_10",
            "10-K",
            "Part III, Item 10 - Directors, Executive Officers and Corporate Governance",
        ),
        (
            "part_iv_item_15",
            "10-K",
            "Part IV, Item 15 - Exhibits and Financial Statement Schedules",
        ),
        ("risk_factors", "10-K", "Risk Factors"),
        ("part_iv_signatures", "10-K", "Part IV Signatures"),
    ],
)
def test_section_labels_depend_on_the_form(name, form, label):
    section = SimpleNamespace(name=name, title=name)
    assert edgar_source.section_label(section, form) == label
    titled = SimpleNamespace(name=name, title="Item 7. Management's Discussion")
    assert edgar_source.section_label(titled, form) == "Item 7. Management's Discussion"


# --- get_financial_facts' explanations (the live tool) ----------------------------------------


def test_an_unknown_concept_names_the_closest_valid_ones(edgar):
    with pytest.raises(edgar_source.UnknownConcept) as info:
        edgar_source.get_fact("AAPL", "pretax_income", "2026-Q3", explain=True)
    message = str(info.value)
    assert "unknown concept 'pretax_income'" in message
    assert "income_before_tax (Income before income taxes)" in message
    assert edgar_source.closest_concepts("current_assets")[0] == "total_current_assets"


def test_a_concept_the_company_does_not_report_says_so(edgar):
    # the fake company reports revenue and net income only, like a bank without COGS
    with pytest.raises(edgar_source.NotReported, match="AAPL does not report cost_of_revenue"):
        edgar_source.get_fact("AAPL", "cost_of_revenue", "2026-Q3", explain=True)


def test_a_reported_concept_missing_for_the_period_lists_the_periods_it_has(edgar):
    with pytest.raises(EdgarNotFound) as info:
        edgar_source.get_fact("AAPL", "revenue", "2019-FY", explain=True)
    assert "reports revenue, but not for 2019-FY" in str(info.value)
    assert FACTS["revenue"]["period"] in str(info.value)
    assert not isinstance(info.value, edgar_source.NotReported)


def test_without_explain_the_026_errors_are_unchanged(edgar):
    for concept in ("pretax_income", "cost_of_revenue"):
        with pytest.raises(EdgarNotFound) as info:
            edgar_source.get_fact("AAPL", concept, "2026-Q3")
        assert str(info.value) == f"no XBRL fact '{concept}' for 2026-Q3 for AAPL"


def test_the_live_tool_replies_with_the_explanation(edgar):
    from stockdesk.agent import graph

    call = {
        "name": "get_financial_facts",
        "args": {"ticker": "AAPL", "concept": "current_liabilities", "period": None},
    }
    reply, _, _, _ = graph.run_tool(call, None, open_setting=True)
    assert reply.startswith("Error: unknown concept 'current_liabilities'")
    assert "total_current_liabilities" in reply
