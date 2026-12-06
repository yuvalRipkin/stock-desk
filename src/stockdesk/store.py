"""PGVector store shared by ingestion, retrieval and evals.

Ingestion creates the schema (init_db); the service, retrieval and evals only check it
(get_store), so they never need DDL rights.
"""

import json
import re
from functools import cache
from typing import Any

import psycopg
import sqlalchemy as sa
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import Column, ColumnDict, PGEngine, PGVectorStore

from stockdesk.answering import AnswerError, FilingNotFound
from stockdesk.config import get_settings

METADATA_COLUMNS = [Column("doc_name", "TEXT"), Column("page", "INTEGER")]


@cache  # one engine (connection pool) per process, for all of this module's own SQL
def engine() -> sa.Engine:
    return sa.create_engine(get_settings().database_url)


TABLE_NAME = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")  # interpolated into SQL, so kept strict


def filter_index_sql(table: str) -> str:
    """DDL for the btree index that filters by filing and page use.

    Search is exact (no vector index), so without it every query computes distances for every
    row in the table; with it, only the filing's rows.
    """
    if not TABLE_NAME.match(table):
        raise ValueError(f"invalid TABLE name {table!r}: use lowercase letters, digits and _")
    return f'CREATE INDEX IF NOT EXISTS "{table}_doc_name_page_idx" ON "{table}" (doc_name, page)'


def ensure_filter_index(table: str) -> None:
    with engine().begin() as conn:
        conn.execute(sa.text(filter_index_sql(table)))


class DimensionMismatch(RuntimeError):
    """The table's vectors have a different dimension than the configured embedding model."""


def table_dimension(table: str) -> int | None:
    """Dimension of the table's embedding column, or None if the table does not exist."""
    query = sa.text(
        "SELECT a.atttypmod FROM pg_attribute a "
        "WHERE a.attrelid = to_regclass(:table) AND a.attname = 'embedding'"
    )
    with engine().connect() as conn:
        dim: int | None = conn.execute(query, {"table": table}).scalar()
    return dim


def check_dimension(table: str, table_dim: int | None, model: str, embedding_dim: int) -> None:
    """Raise DimensionMismatch if an existing table can't hold this model's vectors."""
    if table_dim is not None and table_dim != embedding_dim:
        raise DimensionMismatch(
            f"table {table} stores {table_dim}-dimensional vectors, but EMBEDDING_MODEL={model} "
            f"({embedding_dim} dimensions) does not match. Use the model the table was built "
            "with, or another TABLE."
        )


# --- page text and exhibit cutoff, written at ingestion -------------------------------------------
# Shared by every chunk table: a filing's pages and exhibit cutoff do not depend on chunking.
# "filings" also marks a filing as ingested, so a missing filing is an error, not "no exhibits".
PAGES_DDL = [
    "CREATE TABLE IF NOT EXISTS filings ("
    " doc_name TEXT PRIMARY KEY, exhibit_cutoff INTEGER, page_count INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS filing_pages ("
    " doc_name TEXT NOT NULL REFERENCES filings (doc_name) ON DELETE CASCADE,"
    " page INTEGER NOT NULL, text TEXT NOT NULL, PRIMARY KEY (doc_name, page))",
]


def write_filing(doc_name: str, pages: dict[int, str], exhibit_cutoff: int | None) -> None:
    """Replace a filing's page text and exhibit cutoff (the tables come from init_db)."""
    with engine().begin() as conn:
        conn.execute(sa.text("DELETE FROM filings WHERE doc_name = :doc"), {"doc": doc_name})
        conn.execute(
            sa.text(
                "INSERT INTO filings (doc_name, exhibit_cutoff, page_count) "
                "VALUES (:doc, :cutoff, :n)"
            ),
            {"doc": doc_name, "cutoff": exhibit_cutoff, "n": len(pages)},
        )
        if pages:
            conn.execute(
                sa.text(
                    "INSERT INTO filing_pages (doc_name, page, text) VALUES (:doc, :page, :text)"
                ),
                [{"doc": doc_name, "page": p, "text": t} for p, t in sorted(pages.items())],
            )


def _missing(doc_name: str) -> FilingNotFound:
    return FilingNotFound(f"no pages stored for '{doc_name}'. Run `make ingest`.")


def read_exhibit_cutoff(doc_name: str) -> int | None:
    """The filing's first exhibit page, or None if it has none. Raises FilingNotFound."""
    try:
        with engine().connect() as conn:
            row = conn.execute(
                sa.text("SELECT exhibit_cutoff FROM filings WHERE doc_name = :doc"),
                {"doc": doc_name},
            ).first()
    except sa.exc.ProgrammingError as e:  # the tables were never created
        raise _missing(doc_name) from e
    if row is None:
        raise _missing(doc_name)
    cutoff: int | None = row[0]
    return cutoff


def read_pages(doc_name: str, pages: list[int] | None = None) -> dict[int, str]:
    """Text of the filing's pages (all, or those listed), keyed by page. Raises FilingNotFound
    if the filing was never ingested."""
    query = "SELECT page, text FROM filing_pages WHERE doc_name = :doc"
    params: dict[str, Any] = {"doc": doc_name}
    if pages is not None:
        query += " AND page = ANY(:pages)"
        params["pages"] = list(pages)
    try:
        with engine().connect() as conn:
            found = {p: t for p, t in conn.execute(sa.text(query), params)}
    except sa.exc.ProgrammingError as e:  # the tables were never created
        raise _missing(doc_name) from e
    if not found:
        read_exhibit_cutoff(doc_name)  # raises if the filing is missing; else none matched
    return found


def replace_filing_chunks(
    table: str, doc_name: str, chunks: list[Document], ids: list[str], vectors: list[list[float]]
) -> None:
    """Replace every chunk of doc_name in the table with these, in one transaction.

    Delete-then-insert, so re-ingesting a filing that now splits into fewer chunks leaves no
    stale ones behind, and a failure part way leaves the old chunks in place. Rows are written
    the way PGVectorStore writes them: metadata columns, plus any other metadata as JSON.
    """
    if not TABLE_NAME.match(table):
        raise ValueError(f"invalid TABLE name {table!r}")
    columns = [c.name for c in METADATA_COLUMNS]
    names = ", ".join(f'"{c}"' for c in ["langchain_id", "content", "embedding", *columns])
    params = ", ".join(
        [":id", ":content", "CAST(:embedding AS vector)", *(f":{c}" for c in columns)]
    )
    insert = sa.text(
        f'INSERT INTO "{table}" ({names}, "langchain_metadata") VALUES ({params}, :extra)'
    )
    rows = []
    for chunk, chunk_id, vector in zip(chunks, ids, vectors, strict=True):
        extra = {k: v for k, v in chunk.metadata.items() if k not in columns}
        rows.append(
            {
                "id": chunk_id,
                "content": chunk.page_content,
                "embedding": str([float(x) for x in vector]),
                **{c: chunk.metadata.get(c) for c in columns},
                "extra": json.dumps(extra),
            }
        )
    with engine().begin() as conn:
        conn.execute(sa.text(f'DELETE FROM "{table}" WHERE doc_name = :doc'), {"doc": doc_name})
        if rows:
            conn.execute(insert, rows)


def database_ok() -> bool:
    """True if the database answers a trivial query."""
    try:
        with engine().connect() as conn:
            conn.execute(sa.text("SELECT 1"))
    except sa.exc.SQLAlchemyError:
        return False
    return True


def list_filings() -> list[dict[str, Any]]:
    """Every ingested filing: doc_name, page_count, exhibit_cutoff, by doc_name. Empty if the
    filings table does not exist yet."""
    try:
        with engine().connect() as conn:
            rows = conn.execute(
                sa.text(
                    "SELECT doc_name, page_count, exhibit_cutoff FROM filings ORDER BY doc_name"
                )
            ).mappings()
            return [dict(r) for r in rows]
    except sa.exc.ProgrammingError:
        return []


def embedding_service() -> Embeddings:
    """The embedding client for EMBEDDING_MODEL (tests replace it with a local fake)."""
    settings = get_settings()
    return OpenAIEmbeddings(model=settings.embedding_model, **settings.openai_client_options())


@cache  # PGVectorStore runs on an async SQLAlchemy engine, so it keeps a pool of its own
def pg_engine() -> PGEngine:
    return PGEngine.from_connection_string(url=get_settings().database_url)


# --- schema: created by ingestion (init_db), only checked by everything else ----------------------


class SchemaNotReady(AnswerError):
    """The database lacks a table ingestion creates: run `make ingest` first."""


def init_db() -> None:
    """Create everything ingestion writes to, if missing: the pgvector extension, the pages
    tables, and the configured chunk table with its filter index. Idempotent; only ingestion
    calls it, so the service never needs DDL rights."""
    settings = get_settings()
    with engine().begin() as conn:
        conn.execute(sa.text("CREATE EXTENSION IF NOT EXISTS vector"))
        for ddl in PAGES_DDL:
            conn.execute(sa.text(ddl))
    table_dim = table_dimension(settings.table)
    check_dimension(settings.table, table_dim, settings.embedding_model, settings.embedding_dim)
    if table_dim is None:
        columns: list[Column | ColumnDict] = [*METADATA_COLUMNS]
        try:
            pg_engine().init_vectorstore_table(
                table_name=settings.table,
                vector_size=settings.embedding_dim,
                metadata_columns=columns,
            )
        except sa.exc.ProgrammingError as e:  # DuplicateTable: another process created it
            if not isinstance(e.orig, psycopg.errors.DuplicateTable):
                raise
    ensure_filter_index(settings.table)


def check_schema() -> None:
    """Raise SchemaNotReady if a table is missing, DimensionMismatch if the chunk table was
    built for another embedding model. Read-only."""
    settings = get_settings()
    with engine().connect() as conn:
        missing = [
            t
            for t in ("filings", "filing_pages")
            if conn.execute(sa.text("SELECT to_regclass(:t)"), {"t": t}).scalar() is None
        ]
    table_dim = table_dimension(settings.table)
    if table_dim is None:
        missing.append(settings.table)
    if missing:
        raise SchemaNotReady(
            f"missing table(s) {', '.join(missing)}. Run `make ingest` with TABLE={settings.table}."
        )
    check_dimension(settings.table, table_dim, settings.embedding_model, settings.embedding_dim)


@cache
def get_store() -> PGVectorStore:
    """The vector store for the configured table. Checks the schema; never changes it."""
    settings = get_settings()
    check_schema()
    return PGVectorStore.create_sync(
        engine=pg_engine(),
        table_name=settings.table,
        embedding_service=embedding_service(),
        metadata_columns=[c.name for c in METADATA_COLUMNS],
    )
