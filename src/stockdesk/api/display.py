"""What /ask returns for people to read: citation links, tool-call summaries, figure sources.

Pure functions of an answer and what was retrieved; no API or database calls, except the check
that a FinanceBench PDF exists on disk.
"""

import re
from html import escape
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
TOOL_EVIDENCE: dict[str, SourceKind] = {
    "calculate": "calculation",
    "get_financial_facts": "xbrl",
    "get_price_history": "market_data",
    "get_technical_indicators": "market_data",
}


def pdf_file(doc_name: str) -> Path | None:
    """A FinanceBench filing's PDF on disk, or None (a doc_name never escapes PDF_DIR)."""
    if not PDF_NAME.match(doc_name) or doc_name.startswith("."):
        return None
    path = PDF_DIR / f"{doc_name}.pdf"
    return path if path.is_file() else None


def pdf_path(doc_name: str) -> str | None:
    """The served path of a FinanceBench filing's PDF, or None if there is none on disk."""
    return f"/pdfs/{doc_name}.pdf" if pdf_file(doc_name) else None


def citation(doc_name: str, page: int, section: str | None = None) -> Citation:
    """A cited page. FinanceBench: linked to its PDF page (#page is 1-based; pages here are
    0-based). Live EDGAR filing: the page is a section part, labeled with its section and
    linked to the part's text (/filings/{doc_name}/pages/{page}, which links to sec.gov)."""
    if section is not None:
        url = f"/filings/{doc_name}/pages/{page}"
        return Citation(doc_name=doc_name, page=page, label=section, url=url)
    pdf = pdf_path(doc_name)
    pdf_url = f"{pdf}#page={page + 1}" if pdf else None
    return Citation(doc_name=doc_name, page=page, label=f"page {page}", url=pdf_url)


def citations(
    answer: str, doc_name: str, retrieved: list[int], sections: dict[int, str] | None = None
) -> list[Citation]:
    """Pages the answer cites, in order, keeping only pages that were retrieved (a citation of
    a page the model never saw cannot be checked, so it is not returned as one). sections:
    page -> section name, for a live EDGAR filing."""
    pages, _ = cited_pages(answer)
    sections = sections or {}
    return [citation(doc_name, p, sections.get(p)) for p in pages if p in set(retrieved)]


def page_sections(docs: list[Document], doc_name: str) -> dict[int, str]:
    """page -> section name of the retrieved parts of a live filing (none for FinanceBench)."""
    return {
        d.metadata["page"]: d.metadata["section"]
        for d in docs
        if d.metadata.get("doc_name") == doc_name and d.metadata.get("section")
    }


def page_html(
    doc_name: str, page: int, text: str, section: str | None, meta: dict[str, Any]
) -> str:
    """A page's text as a small dark HTML page; every value escaped."""
    title = escape(section or f"page {page}")
    source = meta.get("url")
    link = (
        f'<p><a href="{escape(source)}" rel="noopener">The filing on sec.gov</a></p>'
        if isinstance(source, str) and source.startswith("https://www.sec.gov/")
        else ""
    )
    about = " · ".join(
        escape(str(meta[k])) for k in ("company", "form", "period_of_report") if meta.get(k)
    )
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{escape(doc_name)}: {title}</title>"
        '<link rel="stylesheet" href="/static/app.css"></head><body><main>'
        f'<div class="panel"><h2>{escape(doc_name)} · {title}</h2>'
        f'<p class="small">{about}</p>{link}'
        f'<div class="answer">{escape(text)}</div></div></main></body></html>'
    )


def shorten(text: str, limit: int = SUMMARY_CHARS) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def tool_label(call: agent.ToolCall) -> str:
    """e.g. get_financial_facts(AAPL, revenue, 2025-Q3)."""
    args = ", ".join(str(v) for v in call.args.values() if v is not None)
    return f"{call.name}({args})"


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


def page_label(d: Document) -> str:
    where = d.metadata.get("section") or f"page {d.metadata['page']}"
    return f"{d.metadata.get('doc_name')} {where}"


def evidence(question: str, docs: list[Document], result: Any) -> list[Evidence]:
    """Everything the model saw that a figure can come from: pages, tool replies, the question."""
    found = [Evidence("filing_text", page_label(d), d.page_content) for d in docs]
    if isinstance(result, agent.AgentResult):
        for c in result.tool_calls:
            kind = TOOL_EVIDENCE.get(c.name)
            if kind is not None and c.result and not c.result.startswith("Error"):
                found.append(Evidence(kind, tool_label(c), c.result))
    found.append(Evidence("question", "the question", question))
    return found


def sources(question: str, result: Any) -> list[FigureSource]:
    """The source of each figure in the answer."""
    traced = figure_sources(result.answer, evidence(question, result.docs, result))
    return [FigureSource(figure=f.figure, source=f.source, detail=f.detail) for f in traced]
