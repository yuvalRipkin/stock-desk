"""Naive retriever: pure vector similarity search within one filing."""

from typing import Any

from langchain_core.documents import Document

from stockdesk.answering import AnswerError
from stockdesk.config import get_settings
from stockdesk.retrieval.exhibits import exhibit_cutoff
from stockdesk.store import get_store
from stockdesk.timing import timed


def doc_filter(doc_name: str) -> dict[str, Any]:
    """Metadata filter for one filing, excluding its exhibit pages if EXCLUDE_EXHIBITS is set."""
    same_doc = {"doc_name": {"$eq": doc_name}}
    cutoff = exhibit_cutoff(doc_name) if get_settings().exclude_exhibits else None
    if cutoff is None:
        return same_doc
    return {"$and": [same_doc, {"page": {"$lt": cutoff}}]}


def retrieve(question: str, doc_name: str, k: int | None = None) -> list[Document]:
    """Return the k chunks of doc_name most similar to the question."""
    if not doc_name:
        raise AnswerError("a search needs a doc_name: retrieval is scoped to one filing")
    if k is None:
        k = get_settings().retrieval_k
    store = get_store()
    where = doc_filter(doc_name)
    # similarity_search() embeds then searches by vector; split so each step can be timed
    with timed("embed_ms"):
        embedding = store.embeddings.embed_query(question)
    with timed("db_ms"):
        return store.similarity_search_by_vector(embedding, k=k, filter=where)
