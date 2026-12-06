"""Page-level helpers for retrievers: full page text, one chunk per page."""

from langchain_core.documents import Document

from stockdesk.store import read_pages, read_sections


def page_texts(doc_name: str, pages: list[int] | None = None) -> dict[int, str]:
    """Full text of a filing's non-empty pages (all, or those listed), keyed by zero-based page.

    Read from the filing_pages table written at ingestion (one indexed query), so there is no
    PDF parsing and no per-process cache at query time.
    """
    return read_pages(doc_name, pages)


def page_sections(doc_name: str, pages: list[int]) -> dict[int, str]:
    """Section name of each listed page of a live EDGAR filing; empty for FinanceBench."""
    return read_sections(doc_name, pages)


def dedup_by_page(docs: list[Document], k: int) -> list[Document]:
    """Keep the first (best-ranked) chunk per (doc_name, page), in rank order, up to k.

    Returns fewer than k chunks if there are fewer distinct pages.
    """
    seen: set[tuple[str | None, int]] = set()
    kept: list[Document] = []
    for doc in docs:
        if len(kept) == k:
            break
        key = (doc.metadata.get("doc_name"), doc.metadata["page"])
        if key not in seen:
            seen.add(key)
            kept.append(doc)
    return kept
