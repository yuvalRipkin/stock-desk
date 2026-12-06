"""The UI page, static files, the read-only PDF route, and the display helpers behind /ask's
citation links, tool-call summaries and figure sources. No network."""

import re

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from stockdesk import agent
from stockdesk.api import app as api
from stockdesk.api import display


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "warm_store", lambda: None)
    monkeypatch.setattr(api, "build_llm", lambda: None)
    monkeypatch.setattr(display, "PDF_DIR", tmp_path)
    (tmp_path / "AMD_2022_10K.pdf").write_bytes(b"%PDF-1.4 fake")
    with TestClient(api.create_app(observability=False)) as c:
        yield c


def test_index_is_the_page_with_a_strict_csp(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "<title>StockDesk</title>" in response.text
    csp = response.headers["content-security-policy"]
    assert "script-src 'self'" in csp and "unsafe-inline" not in csp


def test_static_files_are_served(client):
    js = client.get("/static/app.js")
    assert js.status_code == 200 and "renderResult" in js.text
    assert client.get("/static/app.css").status_code == 200


def test_page_holds_no_secrets(client):
    page = "".join(client.get(p).text for p in ("/", "/static/app.js", "/static/app.css"))
    assert not re.search(r"\bsk-[A-Za-z0-9_-]{16,}|api[_-]?key|apikey|password", page, re.I)
    key = api.get_settings().openai_api_key
    assert key is not None and key.get_secret_value() not in page


def test_page_does_not_use_inner_html(client):
    assert ".innerHTML" not in client.get("/static/app.js").text


def test_pdf_is_served_inline(client):
    response = client.get("/pdfs/AMD_2022_10K.pdf")
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    assert response.content == b"%PDF-1.4 fake"


@pytest.mark.parametrize(
    "path", ["/pdfs/NOPE_2022_10K.pdf", "/pdfs/AMD_2022_10K", "/pdfs/..%2F.env", "/pdfs/.pdf"]
)
def test_pdf_route_refuses_anything_else(client, path):
    assert client.get(path).status_code == 404


def test_pdfs_are_read_only(client):
    assert client.post("/pdfs/AMD_2022_10K.pdf").status_code == 405
    assert client.delete("/pdfs/AMD_2022_10K.pdf").status_code == 405


def test_citation_links_to_the_1_based_pdf_page(monkeypatch, tmp_path):
    monkeypatch.setattr(display, "PDF_DIR", tmp_path)
    (tmp_path / "AMD_2022_10K.pdf").write_bytes(b"x")
    cites = display.citations("Revenue (page 47; page 99).", "AMD_2022_10K", [47, 66])
    assert [(c.page, c.label, c.url) for c in cites] == [
        (47, "page 47", "/pdfs/AMD_2022_10K.pdf#page=48")
    ]
    assert display.citation("NO_PDF_2022_10K", 3).url is None


def test_tool_call_summaries():
    search = agent.ToolCall("search_filings", {"query": "q", "doc_name": "AMD_2022_10K"}, [47, 66])
    calc = agent.ToolCall("calculate", {"expression": "1+1"}, [], result="1+1 = 2")
    missing = agent.ToolCall("search_filings", {"query": "q"}, [])
    assert display.tool_summary(search) == "AMD_2022_10K: pages 47, 66"
    assert display.tool_summary(calc) == "1+1 = 2"
    assert display.tool_summary(missing) == "no pages"
    assert len(display.shorten("word " * 100)) == display.SUMMARY_CHARS


def test_sources_of_a_rag_answer_are_pages():
    doc = Document(page_content="Net revenue 23,601", metadata={"doc_name": "AMD", "page": 47})
    result = agent.AgentResult(
        answer="Answer: 23,601",
        docs=[doc],
        queries=[],
        tool_calls=[],
        steps=0,
        llm_calls=1,
        input_tokens=1,
        output_tokens=1,
        cache_read_tokens=0,
        llm_usage=[],
        context_chars=0,
        timing={},
    )
    [source] = display.sources("What was revenue?", result)
    assert (source.figure, source.source, source.detail) == ("23,601", "filing_text", "AMD page 47")
