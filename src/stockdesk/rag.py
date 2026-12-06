"""Answer a question about one filing: retrieve chunks, build context, call the LLM.

This is the single answering path shared by the CLI (stockdesk.ask) and the evals.
"""

from dataclasses import dataclass
from typing import Any

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from stockdesk import observability as obs
from stockdesk.config import get_settings
from stockdesk.prompts import ANSWER_PROMPTS
from stockdesk.retrieval import get_retriever


class RagError(RuntimeError):
    """Raised when a question can't be answered for a setup reason (config, missing data)."""


class FilingNotFound(RagError):
    """The filing has no chunks in the configured table (not ingested, or a wrong doc_name)."""


@dataclass
class RagResult:
    answer: str
    docs: list[Document]
    queries: list[str]  # searched: the question, then any rewrites
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_tokens: int | None = None  # input tokens served from OpenAI's prompt cache


def build_context(docs: list[Document]) -> str:
    return "\n\n".join(f"[page {d.metadata['page']}]\n{d.page_content}" for d in docs)


def answer(question: str, doc_name: str, k: int | None = None, llm: Any = None) -> RagResult:
    """Retrieve from doc_name and answer. llm: a chat model to reuse (the service builds one
    at startup); by default one is built per call from the settings."""
    settings = get_settings()
    if not settings.llm_model:
        raise RagError("LLM_MODEL is not set. Add LLM_MODEL=<model name> to .env.")

    retrieve = get_retriever(settings.retriever)
    k = k if k is not None else settings.retrieval_k
    with obs.span(obs.RETRIEVAL_SPAN, retriever=settings.retriever, doc_name=doc_name, k=k) as s:
        retrieval = retrieve(question, doc_name, k)
        obs.set_attributes(s, pages=len(retrieval.docs))
    docs = retrieval.docs
    if not docs:
        raise FilingNotFound(f"no chunks found for doc '{doc_name}'. Has it been ingested?")

    if llm is None:
        llm = ChatOpenAI(
            model=settings.llm_model, temperature=0, **settings.openai_client_options()
        )
    with obs.span(obs.LLM_SPAN, mode="rag") as s:
        response = llm.invoke(
            [
                SystemMessage(ANSWER_PROMPTS[settings.answer_prompt]),
                HumanMessage(f"Context:\n{build_context(docs)}\n\nQuestion: {question}"),
            ]
        )
        obs.record_llm_usage(s, settings.llm_model, response.usage_metadata)
    usage = response.usage_metadata or {}
    return RagResult(
        answer=response.text,
        docs=docs,
        queries=retrieval.queries,
        input_tokens=usage.get("input_tokens"),
        output_tokens=usage.get("output_tokens"),
        cache_read_tokens=(usage.get("input_token_details") or {}).get("cache_read"),
    )
