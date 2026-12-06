"""Tests for page helpers, page expansion and retriever dispatch.

No DB, PDFs or LLM: all mocked.
"""

import pytest
from langchain_core.documents import Document

from stockdesk.retrieval import expand, get_retriever, naive
from stockdesk.retrieval import pages as pages_module
from stockdesk.retrieval.pages import dedup_by_page


def chunk(page: int, text: str = "", doc_name: str = "DOC") -> Document:
    return Document(page_content=text or f"p{page}", metadata={"doc_name": doc_name, "page": page})


def pages(docs: list[Document]) -> list[int]:
    return [d.metadata["page"] for d in docs]


# dedup_by_page


def test_keeps_first_chunk_per_page():
    docs = [chunk(3, "best"), chunk(3, "worse"), chunk(7, "only")]

    kept = dedup_by_page(docs, k=5)

    assert [d.page_content for d in kept] == ["best", "only"]


def test_preserves_rank_order():
    docs = [chunk(9), chunk(2), chunk(9), chunk(5), chunk(2), chunk(1)]

    assert pages(dedup_by_page(docs, k=10)) == [9, 2, 5, 1]


def test_respects_k():
    docs = [chunk(1), chunk(1), chunk(2), chunk(3), chunk(4)]

    assert pages(dedup_by_page(docs, k=2)) == [1, 2]


def test_fewer_distinct_pages_than_k():
    docs = [chunk(4), chunk(4), chunk(8)]

    assert pages(dedup_by_page(docs, k=5)) == [4, 8]


def test_empty_list():
    assert dedup_by_page([], k=5) == []


def test_same_page_number_in_different_docs_is_kept():
    docs = [chunk(3, doc_name="A"), chunk(3, doc_name="B")]

    assert len(dedup_by_page(docs, k=5)) == 2


# expand.retrieve

FULL_PAGES = {
    "DOC": {3: "full page three", 7: "full page seven", 9: "full page nine", 12: "page twelve"}
}


@pytest.fixture
def mock_expand(monkeypatch: pytest.MonkeyPatch):
    """Mock the vector search and the pages table; yield the search hits and the page reads."""
    hits: list[Document] = []
    page_reads: list[tuple[str, list[int] | None]] = []

    def fake_read_pages(doc_name: str, pages: list[int] | None = None) -> dict[int, str]:
        page_reads.append((doc_name, pages))
        return {p: t for p, t in FULL_PAGES[doc_name].items() if pages is None or p in pages}

    monkeypatch.setattr(expand.naive, "retrieve", lambda q, doc, k: hits[:k])
    monkeypatch.setattr(pages_module, "read_pages", fake_read_pages)
    yield hits, page_reads


def set_settings(monkeypatch: pytest.MonkeyPatch, **update) -> None:
    settings = expand.get_settings().model_copy(update=update)
    monkeypatch.setattr(expand, "get_settings", lambda: settings)


def set_max_pages(monkeypatch: pytest.MonkeyPatch, n: int) -> None:
    set_settings(monkeypatch, max_pages=n)


def test_expand_returns_full_page_text_in_rank_order(mock_expand, monkeypatch):
    hits, page_reads = mock_expand
    hits += [chunk(7, "chunk a"), chunk(3, "chunk b"), chunk(7, "chunk c"), chunk(9, "chunk d")]
    set_max_pages(monkeypatch, 5)

    docs = expand.retrieve("q", "DOC", k=4)

    assert [d.page_content for d in docs] == [
        "full page seven",
        "full page three",
        "full page nine",
    ]
    assert [d.metadata for d in docs] == [
        {"doc_name": "DOC", "page": 7},
        {"doc_name": "DOC", "page": 3},
        {"doc_name": "DOC", "page": 9},
    ]
    assert page_reads == [("DOC", [7, 3, 9])]  # one query for the kept pages only


def test_expand_respects_max_pages(mock_expand, monkeypatch):
    hits, _ = mock_expand
    hits += [chunk(12), chunk(3), chunk(9), chunk(7)]
    set_max_pages(monkeypatch, 2)

    docs = expand.retrieve("q", "DOC", k=4)

    assert pages(docs) == [12, 3]


# expand through naive, with the store mocked


class FakeStore:
    """Vector store returning canned hits per query, recording every search."""

    def __init__(self, hits_by_query: dict[str, list[Document]]):
        self.hits_by_query = hits_by_query
        self.searches: list[tuple[str, int, dict | None]] = []

    @property
    def embeddings(self):
        return FakeEmbeddings()

    def similarity_search_by_vector(self, embedding: list, k: int, filter: dict | None = None):
        query = embedding[0]  # FakeEmbeddings "embeds" a query as [query]
        self.searches.append((query, k, filter))
        return self.hits_by_query[query][:k]


class FakeEmbeddings:
    def embed_query(self, text: str) -> list:
        return [text]


def test_expand_searches_the_question_once_scoped_to_the_filing(monkeypatch):
    settings = expand.get_settings().model_copy(update={"max_pages": 5, "exclude_exhibits": False})
    monkeypatch.setattr(expand, "get_settings", lambda: settings)
    monkeypatch.setattr(naive, "get_settings", lambda: settings)
    store = FakeStore({"q": [chunk(7, "a"), chunk(3, "b"), chunk(7, "c")]})
    monkeypatch.setattr(naive, "get_store", lambda: store)
    monkeypatch.setattr(pages_module, "read_pages", lambda name, pages=None: {})

    result = expand.search("q", "DOC", k=4)

    assert result.queries == ["q"]
    assert store.searches == [("q", 4, {"doc_name": {"$eq": "DOC"}})]
    assert pages(result.docs) == [7, 3]


def test_naive_search_reports_the_question_as_its_only_query(monkeypatch):
    monkeypatch.setattr(naive, "retrieve", lambda q, doc, k: [chunk(1)])

    result = naive.search("q", "DOC", 5)

    assert result.queries == ["q"]
    assert pages(result.docs) == [1]


# get_retriever


def test_dispatch_returns_the_right_retriever():
    assert get_retriever("naive") is naive.search
    assert get_retriever("expand") is expand.search


@pytest.mark.parametrize("name", ["bm25", "dedup"])
def test_dispatch_rejects_unknown_name(name: str):
    with pytest.raises(ValueError, match=f"unknown retriever '{name}'"):
        get_retriever(name)
