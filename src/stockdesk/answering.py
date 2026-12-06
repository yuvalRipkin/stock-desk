"""What the RAG pipeline and the agent share: their error types and the context format."""

from langchain_core.documents import Document


class AnswerError(RuntimeError):
    """A question can't be answered for a setup reason (config, missing data)."""


class FilingNotFound(AnswerError):
    """The filing was never ingested, or has no chunks in the configured table."""


def build_context(docs: list[Document]) -> str:
    """Pages as the model reads them: each headed by its page number."""
    return "\n\n".join(f"[page {d.metadata['page']}]\n{d.page_content}" for d in docs)
