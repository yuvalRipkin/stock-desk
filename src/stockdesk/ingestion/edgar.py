"""Ingest a live SEC filing from EDGAR (edgartools' section extraction) for RAG.

    make fetch-edgar TICKER=AAPL FORM=10-Q [YEAR=2025] [PERIOD=Q3]

The citation unit of an EDGAR filing is its section (e.g. "Part I, Item 2 - MD&A"). Sections
vary from a paragraph to a 200k-character financial statements item, so each is stored as one
or more parts of at most PART_CHARS characters, split at paragraph boundaries. A part is a row
of filing_pages (page = its position in the filing) holding its section's name and order, so
page expansion sends whole parts and citations name the section. Chunks are cut from parts with
the same splitter as the PDFs, and everything (filings row, parts, chunks) is replaced in one
transaction: re-ingesting a filing is idempotent.
"""

import argparse
import sys

from langchain_core.documents import Document

from stockdesk import edgar_source
from stockdesk.config import get_settings
from stockdesk.edgar_source import EdgarFiling, FilingRef
from stockdesk.ingestion.ingestion import chunk_ids, split
from stockdesk.store import get_store, init_db, read_filing, write_edgar_filing

PART_CHARS = 6000  # a section part: about 1.5 FinanceBench PDF pages


def split_section(text: str, limit: int = PART_CHARS) -> list[str]:
    """A section's text in parts of at most `limit` characters, cut at blank lines where it
    can, else at line ends, else hard."""
    parts: list[str] = []
    current = ""
    for block in _blocks(text, limit):
        if current and len(current) + 2 + len(block) > limit:
            parts.append(current)
            current = ""
        current = f"{current}\n\n{block}" if current else block
    if current:
        parts.append(current)
    return parts


def _blocks(text: str, limit: int) -> list[str]:
    """Paragraphs, with any paragraph longer than `limit` cut at line ends, then hard."""
    out = []
    for para in (p.strip() for p in text.split("\n\n")):
        if not para:
            continue
        if len(para) <= limit:
            out.append(para)
            continue
        line_block = ""
        for line in para.split("\n"):
            while len(line) > limit:
                out.append(line[:limit])
                line = line[limit:]
            if line_block and len(line_block) + 1 + len(line) > limit:
                out.append(line_block)
                line_block = ""
            line_block = f"{line_block}\n{line}" if line_block else line
        if line_block:
            out.append(line_block)
    return out


def filing_pages(filing: EdgarFiling) -> list[tuple[str, int, str]]:
    """(section name, section order, part text) for every part, in document order."""
    pages = []
    for order, section in enumerate(filing.sections):
        for part in split_section(section.text):
            pages.append((section.name, order, part))
    return pages


def filing_meta(ref: FilingRef) -> dict[str, object]:
    return {
        "doc_name": ref.doc_name,
        "ticker": ref.ticker,
        "company": ref.company,
        "form": ref.form,
        "fiscal_year": ref.fiscal_year,
        "fiscal_period": ref.fiscal_period,
        "period_of_report": ref.period_of_report,
        "filing_date": ref.filing_date,
        "accession": ref.accession,
        "url": ref.url,
    }


def ingest(filing: EdgarFiling) -> tuple[int, int]:
    """Embed and store a loaded filing (replacing any earlier copy); returns (parts, chunks)."""
    doc = filing.ref.doc_name
    pages = filing_pages(filing)
    if not pages:
        raise edgar_source.EdgarNotFound(f"{doc}: no text extracted")
    docs = [
        Document(page_content=text, metadata={"doc_name": doc, "page": i})
        for i, (_, _, text) in enumerate(pages)
    ]
    chunks = split(docs)
    vectors = get_store().embeddings.embed_documents([c.page_content for c in chunks])
    write_edgar_filing(
        get_settings().table, filing_meta(filing.ref), pages, chunks, chunk_ids(chunks), vectors
    )
    return len(pages), len(chunks)


def fetch_and_ingest(ref: FilingRef, force: bool = False) -> bool:
    """Ingest the filing unless it already is (force: re-ingest); True if it was ingested now."""
    if not force and read_filing(ref.doc_name) is not None:
        return False
    ingest(edgar_source.load_filing(ref))
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch and ingest one SEC filing from EDGAR.")
    parser.add_argument("--ticker", required=True)
    parser.add_argument("--form", choices=edgar_source.FORMS, default="10-K")
    parser.add_argument("--year", type=int, default=None, help="fiscal year (dei); default latest")
    parser.add_argument("--period", default=None, help="fiscal period: FY, Q1, Q2 or Q3")
    parser.add_argument("--date", default=None, help="8-K: the filing date nearest YYYY-MM-DD")
    parser.add_argument("--force", action="store_true", help="re-ingest if already stored")
    args = parser.parse_args(argv)
    try:
        init_db()  # ingestion creates the schema (and the live-filing columns) if missing
        ref = edgar_source.find_filing(
            args.ticker, args.form, args.year, args.period and args.period.upper(), args.date
        )
        print(
            f"{ref.doc_name}: {ref.company} {ref.form}, fiscal {ref.fiscal_year} "
            f"{ref.fiscal_period}, period {ref.period_of_report}, filed {ref.filing_date}"
        )
        if not args.force and read_filing(ref.doc_name) is not None:
            print("already ingested (use --force to re-ingest)")
            return 0
        filing = edgar_source.load_filing(ref)
        parts, chunks = ingest(filing)
    except edgar_source.EdgarNotConfigured as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except edgar_source.EdgarNotFound as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"{len(filing.sections)} sections, {parts} parts, {chunks} chunks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
