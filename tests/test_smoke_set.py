"""The smoke-set runner (evals.smoke): one question through /ask's path, and its summary."""

from stockdesk.api.app import ApiError
from stockdesk.evals import smoke


def test_ask_records_api_errors(monkeypatch):
    def ambiguous(question, doc_name, mode, llm):
        raise ApiError(422, "ambiguous_filing", "several filings", [{"doc_name": "A"}])

    monkeypatch.setattr(smoke, "answer_question", ambiguous)
    assert smoke.ask("q", "agent", llm=None) == {
        "error": "422 ambiguous_filing: several filings",
        "details": [{"doc_name": "A"}],
    }


def test_summary_shows_routing_answer_and_sources():
    record = {
        "id": "x-1",
        "question": "Revenue?",
        "filing": "AAPL_10Q_1",
        "result": {
            "doc_name": "AAPL_10Q_1",
            "final_answer": "$109.4 billion",
            "answer": "...",
            "figure_sources": [{"figure": "$109.4 billion", "source": "xbrl", "detail": "f"}],
            "citations": [{"label": "Part I, Item 2"}],
            "tool_calls": [{"name": "get_financial_facts"}],
            "latency_ms": 1500.0,
            "cost_usd": 0.002,
        },
    }
    text = "\n".join(smoke.summary_lines(record))
    assert "AAPL_10Q_1 (expected filing)" in text and "xbrl" in text and "1.5 s" in text
    assert "ERROR" in "\n".join(smoke.summary_lines({**record, "result": {"error": "boom"}}))
