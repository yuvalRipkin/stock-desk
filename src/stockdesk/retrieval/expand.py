"""Page-expansion retriever: vector search for chunks, then send their whole pages.

Searches for k chunks, keeps the first MAX_PAGES distinct pages in rank order, and returns one
Document per page holding that page's full text, so a passage the splitter cut across chunks
reaches the model intact.
"""

from langchain_core.documents import Document

from stockdesk.config import get_settings
from stockdesk.retrieval import Retrieval, naive
from stockdesk.retrieval.pages import dedup_by_page, page_texts
from stockdesk.timing import timed


def search(question: str, doc_name: str | None = None, k: int | None = None) -> Retrieval:
    """Full text of up to MAX_PAGES pages whose chunks rank best, and the query searched."""
    settings = get_settings()
    if k is None:
        k = settings.retrieval_k
    hits = naive.retrieve(question, doc_name, k)
    pages = []
    with timed("pages_ms"):
        kept = dedup_by_page(hits, settings.max_pages)
        texts: dict[str, dict[int, str]] = {}  # one query per filing (one, when doc_name is set)
        for name in dict.fromkeys(h.metadata["doc_name"] for h in kept):
            texts[name] = page_texts(
                name, [h.metadata["page"] for h in kept if h.metadata["doc_name"] == name]
            )
        for hit in kept:
            name, page = hit.metadata["doc_name"], hit.metadata["page"]
            text = texts[name].get(page, hit.page_content)
            pages.append(Document(page_content=text, metadata={"doc_name": name, "page": page}))
    return Retrieval(docs=pages, queries=[question])


def retrieve(question: str, doc_name: str | None = None, k: int | None = None) -> list[Document]:
    """The pages from search(), without the queries."""
    return search(question, doc_name, k).docs
