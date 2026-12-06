"""Tests for the routing-accuracy eval (fake resolver; no network)."""

from stockdesk import routing
from stockdesk.evals import routing_eval
from stockdesk.evals.dataset import EvalCase
from stockdesk.routing import FilingQuery, Resolution, parse_doc_name


def case(id: str, doc_name: str) -> EvalCase:
    return EvalCase(id, doc_name, f"question {id}", "gold", [], [])


def fake_resolve(results: dict[str, Resolution]):
    def resolve(question, llm=None, filings=None):
        return results[question]

    return resolve


def test_route_case_scores_against_gold(monkeypatch):
    amd = parse_doc_name("AMD_2022_10K")
    old = parse_doc_name("AMD_2015_10K")
    q = FilingQuery(company="AMD", fiscal_year=None, quarter=None, report_type=None)
    monkeypatch.setattr(
        routing,
        "resolve",
        fake_resolve(
            {
                "question 1": Resolution("resolved", q, filing=amd),
                "question 2": Resolution("resolved", q, filing=amd),
                "question 3": Resolution("ambiguous", q, candidates=[old, amd]),
                "question 4": Resolution("unresolved", None),
            }
        ),
    )
    records = [
        routing_eval.route_case(case(str(i), gold), split, None, [])
        for i, gold, split in [
            (1, "AMD_2022_10K", "dev"),
            (2, "AMD_2015_10K", "test"),
            (3, "AMD_2015_10K", "test"),
            (4, "AMD_2022_10K", "test"),
        ]
    ]
    assert [r.correct for r in records] == [True, False, False, False]
    assert records[2].gold_in_candidates and records[2].candidates == [
        "AMD_2015_10K",
        "AMD_2022_10K",
    ]
    assert records[0].extracted == q.model_dump()

    summary = routing_eval.summarize(records)
    assert summary["all"] == {
        "n": 4,
        "correct": 1,
        "accuracy": 0.25,
        "wrong_filing": 1,
        "ambiguous": 1,
        "unresolved": 1,
        "error": 0,
        "ambiguous_with_gold": 1,
    }
    assert summary["dev"]["accuracy"] == 1.0 and summary["test"]["accuracy"] == 0.0
    assert "-> AMD_2022_10K" in routing_eval.describe_miss(records[1])
    assert "(gold among them)" in routing_eval.describe_miss(records[2])


def test_route_case_records_errors(monkeypatch):
    def boom(question, llm=None, filings=None):
        raise ValueError("bad reply")

    monkeypatch.setattr(routing, "resolve", boom)
    r = routing_eval.route_case(case("1", "AMD_2022_10K"), "dev", None, [])
    assert r.status == "error" and r.error == "ValueError: bad reply" and not r.correct
