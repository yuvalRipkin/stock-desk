"""End to end against a real pgvector database: ingest a small fixture filing with a local
hashing embedding model, then retrieve. No OpenAI calls (the conftest blocks all but loopback).

Run: DATABASE_URL=postgresql+psycopg://... uv run pytest -m integration
(CI runs it against a pgvector service container; locally, use a throwaway database: it creates
and drops the table it_chunks and the fixture filing's rows.)
"""

import hashlib
import math
import re

import pytest
import sqlalchemy as sa
from langchain_core.embeddings import Embeddings

from stockdesk import config, store
from stockdesk.ingestion import ingestion
from stockdesk.retrieval import expand, naive

pytestmark = pytest.mark.integration

DOC = "IT_FIXTURE_2022_10K"
TABLE = "it_chunks"
DIM = 64
PAGES = [
    "Item 1. Business. The company designs processors and graphics products.",
    "Consolidated Statements of Operations. Net revenue 23,601. Operating income 1,264.",
    "Consolidated Balance Sheets. Total assets 67,580. Cash and cash equivalents 4,835.",
    "SIGNATURES Pursuant to the requirements of Section 13 or 15(d) of the Securities Exchange "
    "Act of 1934, the registrant has duly caused this report to be signed.",
    "Exhibit 10.1 Indemnification agreement. Operating income operating income net revenue.",
]


def make_pdf(pages: list[str]) -> bytes:
    """A minimal valid PDF with one line of Helvetica text per page.

    Objects: 1 catalog, 2 page tree, 3 font, then a (content stream, page) pair per page.
    """
    page_ids = [5 + 2 * i for i in range(len(pages))]
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{' '.join(f'{p} 0 R' for p in page_ids)}] /Count {len(pages)} >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for text, page_id in zip(pages, page_ids, strict=True):
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 8 Tf 20 750 Td ({escaped}) Tj ET"
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
        objects.append(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Contents {page_id - 1} 0 R /Resources << /Font << /F1 3 0 R >> >> >>"
        )
    body, offsets = b"%PDF-1.4\n", []
    for number, obj in enumerate(objects, 1):
        offsets.append(len(body))
        body += f"{number} 0 obj\n{obj}\nendobj\n".encode("latin-1")
    xref = len(body)
    body += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    body += "".join(f"{o:010d} 00000 n \n" for o in offsets).encode()
    trailer = f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
    return body + trailer.encode()


class HashingEmbeddings(Embeddings):
    """Bag of hashed words, L2-normalized: texts sharing words are close in cosine distance."""

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * DIM
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            vec[int(hashlib.md5(token.encode()).hexdigest(), 16) % DIM] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def clear_caches() -> None:
    config.get_settings.cache_clear()
    store.get_store.cache_clear()
    store.engine.cache_clear()
    store.pg_engine.cache_clear()


def drop_fixture(database_url: str) -> None:
    engine = sa.create_engine(database_url)
    with engine.begin() as conn:
        conn.execute(sa.text(f'DROP TABLE IF EXISTS "{TABLE}"'))
        if conn.execute(sa.text("SELECT to_regclass('filings')")).scalar():
            conn.execute(sa.text("DELETE FROM filings WHERE doc_name = :d"), {"d": DOC})
    engine.dispose()


@pytest.fixture
def ingested(tmp_path, monkeypatch):
    for key, value in {
        "TABLE": TABLE,
        "EMBEDDING_MODEL": "hash-test",
        "RETRIEVER": "expand",
        "EXCLUDE_EXHIBITS": "true",
        "MAX_PAGES": "5",
        "RETRIEVAL_K": "10",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setitem(config.EMBEDDING_DIMS, "hash-test", DIM)
    clear_caches()
    database_url = config.get_settings().database_url
    drop_fixture(database_url)
    (tmp_path / f"{DOC}.pdf").write_bytes(make_pdf(PAGES))
    monkeypatch.setattr(store, "embedding_service", HashingEmbeddings)
    monkeypatch.setattr(ingestion, "PDF_DIR", tmp_path)
    monkeypatch.setattr(ingestion, "split_doc_names", lambda split: [DOC])
    ingestion.main(["--split", "dev"])
    yield database_url
    drop_fixture(database_url)
    clear_caches()


def chunk_count(database_url: str) -> int:
    engine = sa.create_engine(database_url)
    with engine.connect() as conn:
        n = conn.execute(sa.text(f'SELECT count(*) FROM "{TABLE}" WHERE doc_name = :d'), {"d": DOC})
        count = n.scalar()
    engine.dispose()
    return count


def test_ingestion_stores_pages_and_the_exhibit_cutoff(ingested):
    assert store.read_exhibit_cutoff(DOC) == 4
    pages = store.read_pages(DOC)
    assert sorted(pages) == [0, 1, 2, 3, 4]
    assert "Operating income 1,264" in pages[1]
    assert any(f["doc_name"] == DOC for f in store.list_filings())


def test_retrieval_end_to_end_ranks_the_statement_and_skips_exhibits(ingested):
    docs = expand.retrieve("operating income and net revenue", DOC)
    pages = [d.metadata["page"] for d in docs]
    assert pages[0] == 1  # the income statement
    assert 4 not in pages  # the exhibit page repeats the words but is excluded
    assert "Operating income 1,264" in docs[0].page_content  # full page text from the DB
    chunks = naive.retrieve("cash and cash equivalents", DOC, k=3)
    assert chunks[0].metadata["page"] == 2


def test_the_store_refuses_a_database_ingestion_has_not_set_up(monkeypatch):
    monkeypatch.setenv("TABLE", "it_never_ingested")
    monkeypatch.setitem(config.EMBEDDING_DIMS, "hash-test", DIM)
    monkeypatch.setenv("EMBEDDING_MODEL", "hash-test")
    clear_caches()
    try:
        with pytest.raises(store.SchemaNotReady, match="it_never_ingested"):
            store.get_store()
        assert store.table_dimension("it_never_ingested") is None  # checked, not created
    finally:
        clear_caches()


def test_reingesting_replaces_the_filings_chunks(ingested):
    before = chunk_count(ingested)
    engine = sa.create_engine(ingested)
    with engine.begin() as conn:  # a chunk the filing no longer splits into
        conn.execute(
            sa.text(
                f'INSERT INTO "{TABLE}" (langchain_id, content, embedding, doc_name, page) '
                "VALUES (gen_random_uuid(), 'stale', CAST(:v AS vector), :d, 0)"
            ),
            {"v": str([0.0] * DIM), "d": DOC},
        )
    engine.dispose()
    assert chunk_count(ingested) == before + 1
    ingestion.main(["--split", "dev"])
    assert chunk_count(ingested) == before > 0


EDGAR_DOC_SECTIONS = [
    ("Part I, Item 1 - Financial Statements", "Net sales 109,417. Cost of sales 57,000. " * 40),
    (
        "Part I, Item 2 - Management's Discussion and Analysis",
        "Services revenue grew on App Store.",
    ),
]


def edgar_filing(accession: str = "0000000000-26-000001"):
    from stockdesk.edgar_source import EdgarFiling, FilingRef, SectionText

    ref = FilingRef(
        "ITX",
        "Integration Test Inc.",
        1,
        "10-Q",
        accession,
        "2026-07-31",
        "2026-06-27",
        2026,
        "Q3",
        "https://www.sec.gov/x.htm",
    )
    return EdgarFiling(ref, [SectionText(n, t) for n, t in EDGAR_DOC_SECTIONS])


def test_edgar_ingestion_is_idempotent_and_atomic(ingested, monkeypatch):
    from stockdesk.ingestion import edgar as edgar_ingest

    filing = edgar_filing()
    doc = filing.ref.doc_name
    try:
        monkeypatch.setattr(edgar_ingest, "PART_CHARS", 1000)  # several parts per section
        edgar_ingest.ingest(filing)
        first = chunk_count_of(ingested, doc)
        edgar_ingest.ingest(filing)  # again: one copy, not two
        assert chunk_count_of(ingested, doc) == first > 0
        row = store.read_filing(doc)
        assert row is not None and row["source"] == "edgar" and row["fiscal_period"] == "Q3"
        sections = store.read_sections(doc, list(range(row["page_count"])))
        assert set(sections.values()) == {name for name, _ in EDGAR_DOC_SECTIONS}

        # retrieval returns whole parts, tagged with their section
        docs = expand.retrieve("App Store services revenue", doc)
        assert docs[0].metadata["section"].startswith("Part I, Item 2")

        # a write that fails part way leaves the previous copy intact
        def bad_vectors(texts):
            return [[0.0] * (DIM + 1) for _ in texts]  # the wrong dimension: the insert fails

        monkeypatch.setattr(store.get_store().embeddings, "embed_documents", bad_vectors)
        with pytest.raises(sa.exc.SQLAlchemyError):
            edgar_ingest.ingest(filing)
        assert chunk_count_of(ingested, doc) == first
        assert store.read_filing(doc) is not None
    finally:
        engine = sa.create_engine(ingested)
        with engine.begin() as conn:
            conn.execute(sa.text("DELETE FROM filings WHERE doc_name = :d"), {"d": doc})
            conn.execute(sa.text(f'DELETE FROM "{TABLE}" WHERE doc_name = :d'), {"d": doc})
        engine.dispose()


def chunk_count_of(database_url: str, doc: str) -> int:
    engine = sa.create_engine(database_url)
    with engine.connect() as conn:
        n = conn.execute(sa.text(f'SELECT count(*) FROM "{TABLE}" WHERE doc_name = :d'), {"d": doc})
        count = n.scalar()
    engine.dispose()
    return count
