"""Load manifest PDFs, split each page into chunks and write them to the vector store.

Each filing's page text and exhibit cutoff are also written to the filings / filing_pages tables
(shared by all chunk tables), which retrieval reads at query time.
"""

import argparse
import uuid
from collections import defaultdict

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from stockdesk.config import get_settings
from stockdesk.data import PDF_DIR, SPLITS, split_doc_names
from stockdesk.retrieval.exhibits import find_exhibit_cutoff
from stockdesk.store import get_store, init_db, replace_filing_chunks, write_filing


def load_pdf(doc_name: str) -> list[Document]:
    """Return one Document per non-empty page of the filing's PDF, with zero-based page numbers."""
    reader = PdfReader(PDF_DIR / f"{doc_name}.pdf")
    docs = []
    for i, page in enumerate(reader.pages):
        text = (page.extract_text() or "").replace("\x00", "")
        if text.strip():
            docs.append(Document(page_content=text, metadata={"doc_name": doc_name, "page": i}))
    return docs


def splitter() -> RecursiveCharacterTextSplitter:
    settings = get_settings()
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap
    )


def split(docs: list[Document]) -> list[Document]:
    """Split pages into chunks of CHUNK_SIZE characters with CHUNK_OVERLAP, keeping metadata."""
    return splitter().split_documents(docs)


def store_pages(doc_name: str, docs: list[Document]) -> int | None:
    """Write the filing's page text and exhibit cutoff; return the cutoff."""
    pages = {d.metadata["page"]: d.page_content for d in docs}
    cutoff = find_exhibit_cutoff(pages)
    write_filing(doc_name, pages, cutoff)
    return cutoff


def chunk_ids(chunks: list[Document]) -> list[str]:
    """Stable ids (uuid5 of doc_name:page:index): the same chunk keeps its id across ingests."""
    counters: defaultdict[tuple[str, int], int] = defaultdict(int)
    ids = []
    for c in chunks:
        key = (c.metadata["doc_name"], c.metadata["page"])
        stable = f"{key[0]}:{key[1]}:{counters[key]}"
        counters[key] += 1
        ids.append(str(uuid.uuid5(uuid.NAMESPACE_URL, stable)))
    return ids


def main(argv: list[str] | None = None) -> None:
    """Ingest every filing of a split into the configured vector store table."""
    parser = argparse.ArgumentParser(description="Chunk, embed and store a split's filings.")
    parser.add_argument("--split", choices=SPLITS, default="dev", help="default: dev")
    args = parser.parse_args(argv)
    settings = get_settings()
    names = split_doc_names(args.split)
    print(f"table {settings.table}, {args.split}: {len(names)} filings")
    init_db()  # the only place tables are created
    store = get_store()
    for name in names:
        docs = load_pdf(name)
        store_pages(name, docs)
        chunks = split(docs)
        vectors = store.embeddings.embed_documents([c.page_content for c in chunks])
        replace_filing_chunks(settings.table, name, chunks, chunk_ids(chunks), vectors)
        print(f"{name}: {len(docs)} pages, {len(chunks)} chunks")


if __name__ == "__main__":
    main()
