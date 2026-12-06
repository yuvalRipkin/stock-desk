"""What /ask returns for people to read: citation links, tool-call summaries, figure sources.

Pure functions of an answer and what was retrieved; no API or database calls, except the check
that a FinanceBench PDF exists on disk.
"""

import re
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from stockdesk import agent
from stockdesk.answer_format import cited_pages
from stockdesk.api.schemas import Citation, FigureSource, ToolCallOut
from stockdesk.data import PDF_DIR
from stockdesk.provenance import Evidence, SourceKind, figure_sources

PDF_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")  # a doc_name that may be a PDF file name
SUMMARY_CHARS = 160
# the kind of evidence each tool's reply is; search_filings replies are pages (filing text)
TOOL_EVIDENCE: dict[str, SourceKind] = {"calculate": "calculation"}


def pdf_file(doc_name: str) -> Path | None:
    """A FinanceBench filing's PDF on disk, or None (a doc_name never escapes PDF_DIR)."""
    if not PDF_NAME.match(doc_name) or doc_name.startswith("."):
        return None
    path = PDF_DIR / f"{doc_name}.pdf"
    return path if path.is_file() else None


def pdf_path(doc_name: str) -> str | None:
    """The served path of a FinanceBench filing's PDF, or None if there is none on disk."""
    return f"/pdfs/{doc_name}.pdf" if pdf_file(doc_name) else None


def citation(doc_name: str, page: int) -> Citation:
    """A cited page, linked to its PDF page (#page is 1-based; pages here are 0-based)."""
    pdf = pdf_path(doc_name)
    url = f"{pdf}#page={page + 1}" if pdf else None
    return Citation(doc_name=doc_name, page=page, label=f"page {page}", url=url)


def citations(answer: str, doc_name: str, retrieved: list[int]) -> list[Citation]:
    """Pages the answer cites, in order, keeping only pages that were retrieved (a citation of
    a page the model never saw cannot be checked, so it is not returned as one)."""
    pages, _ = cited_pages(answer)
    return [citation(doc_name, p) for p in pages if p in set(retrieved)]


def shorten(text: str, limit: int = SUMMARY_CHARS) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def tool_summary(call: agent.ToolCall) -> str:
    """What a tool call returned, in a line: the pages a search found, or the reply."""
    if call.name == "search_filings":
        if not call.pages:
            return shorten(call.result) if call.result else "no pages"
        doc = call.args.get("doc_name")
        where = f"{doc}: " if isinstance(doc, str) and doc else ""
        return f"{where}pages {', '.join(map(str, call.pages))}"
    return shorten(call.result or "")


def tool_calls(result: Any) -> list[ToolCallOut]:
    """The agent's tool calls, in order; empty for a RAG answer."""
    if not isinstance(result, agent.AgentResult):
        return []
    return [
        ToolCallOut(name=c.name, args=c.args, summary=tool_summary(c), ms=c.ms)
        for c in result.tool_calls
    ]


def evidence(question: str, docs: list[Document], result: Any) -> list[Evidence]:
    """Everything the model saw that a figure can come from: pages, tool replies, the question."""
    found = [
        Evidence(
            "filing_text", f"{d.metadata.get('doc_name')} page {d.metadata['page']}", d.page_content
        )
        for d in docs
    ]
    if isinstance(result, agent.AgentResult):
        for c in result.tool_calls:
            kind = TOOL_EVIDENCE.get(c.name)
            if kind is not None and c.result:
                found.append(Evidence(kind, c.name, c.result))
    found.append(Evidence("question", "the question", question))
    return found


def sources(question: str, result: Any) -> list[FigureSource]:
    """The source of each figure in the answer."""
    traced = figure_sources(result.answer, evidence(question, result.docs, result))
    return [FigureSource(figure=f.figure, source=f.source, detail=f.detail) for f in traced]
