"""Tracing answer figures to their sources (stockdesk.provenance)."""

from stockdesk.provenance import Evidence, figure_sources


def test_figure_sources_prefer_structured_sources():
    evidence = [
        Evidence("filing_text", "AMD_2022_10K page 47", "Net revenue was $23,601 million"),
        Evidence("xbrl", "get_financial_facts", "Revenues FY2022: 23601000000"),
        Evidence("calculation", "calculate", "(23601 - 16434) / 16434 * 100 = 43.61"),
        Evidence("question", "the question", "What was revenue in 2022?"),
    ]
    answer = (
        "Revenue was $23,601 million, up 43.61%; another 7.5% (page 47).\nAnswer: $23.6 billion"
    )
    traced = figure_sources(answer, evidence)
    assert [(f.figure, f.source) for f in traced] == [
        ("$23,601 million", "xbrl"),
        ("43.61%", "calculation"),
        ("7.5%", "unverified"),
        ("$23.6 billion", "xbrl"),
    ]


def test_each_figure_text_is_listed_once():
    evidence = [Evidence("filing_text", "p1", "42")]
    assert [f.figure for f in figure_sources("42, then 42 again", evidence)] == ["42"]


def test_dates_accessions_and_doc_names_are_not_figures():
    evidence = [Evidence("market_data", "m", "close 138.81")]
    answer = (
        "Filed 2026-07-31 (AAPL_10Q_0000320193-26-000020, accession 0000320193-26-000020); "
        "the close was 138.81."
    )
    assert [(f.figure, f.source) for f in figure_sources(answer, evidence)] == [
        ("138.81", "market_data")
    ]
