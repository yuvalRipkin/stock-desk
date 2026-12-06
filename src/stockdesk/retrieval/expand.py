"""Page-expansion retriever: vector search for chunks, then send their whole pages.

Searches for k chunks, keeps the first MAX_PAGES distinct pages in rank order, and returns one
Document per page holding that page's full text, so a passage the splitter cut across chunks
reaches the model intact.
"""

from langchain_core.documents import Document

from stockdesk.config import get_settings
from stockdesk.retrieval import naive
from stockdesk.retrieval.pages import dedup_by_page, page_texts
from stockdesk.timing import timed


def retrieve(question: str, doc_name: str, k: int | None = None) -> list[Document]:
    """Full text of up to MAX_PAGES pages of doc_name whose chunks rank best, in rank order."""
    settings = get_settings()
    if k is None:
        k = settings.retrieval_k
    hits = naive.retrieve(question, doc_name, k)
    with timed("pages_ms"):
        kept = dedup_by_page(hits, settings.max_pages)
        texts = page_texts(doc_name, [h.metadata["page"] for h in kept]) if kept else {}
        return [
            Document(
                page_content=texts.get(h.metadata["page"], h.page_content),
                metadata={"doc_name": doc_name, "page": h.metadata["page"]},
            )
            for h in kept
        ]
