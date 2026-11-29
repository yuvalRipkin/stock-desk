import json

import pytest

from stockdesk.evals import ci_eval
from stockdesk.evals.dataset import EvalCase
from stockdesk.evals.runner import QuestionRecord


def results(outcomes: dict[tuple[str, str], list[bool]]) -> dict:
    n_runs = len(next(iter(outcomes.values())))
    return {
        "config": {"llm_model": "m", "retrieval_k": 10},
        "runs": [
            {
                "records": [
                    {"id": qid, "doc_name": doc, "correct": c[i]}
                    for (doc, qid), c in outcomes.items()
                ]
            }
            for i in range(n_runs)
        ],
    }


def test_pick_subset_keeps_stable_questions_lowest_ids_per_filing():
    r = results(
        {
            ("A", "q1"): [True, True],
            ("A", "q2"): [True, False],  # unstable: skipped
            ("A", "q3"): [False, False],
            ("A", "q4"): [True, True],  # third stable one in A: over the limit
            ("B", "q5"): [True, True],
        }
    )
    assert [q["id"] for q in ci_eval.pick_subset(r, per_filing=2)] == ["q1", "q3", "q5"]


def test_make_baseline_records_accuracy_and_threshold():
    r = results({("A", "q1"): [True], ("A", "q3"): [False], ("B", "q5"): [True]})
    b = ci_eval.make_baseline(r, "src.json", max_drop=0.25)
    assert b["question_ids"] == ["q1", "q3", "q5"]
    assert b["baseline_accuracy"] == pytest.approx(2 / 3) and b["max_drop"] == 0.25
    assert b["config"] == r["config"]


@pytest.mark.parametrize(("accuracy", "passed"), [(0.7, True), (0.5, True), (0.4, False)])
def test_verdict_fails_only_beyond_max_drop(accuracy, passed):
    assert ci_eval.verdict(accuracy, {"baseline_accuracy": 0.7, "max_drop": 0.2}) == (
        passed,
        pytest.approx(0.5),
    )


def test_config_diff_reports_changed_baseline_keys():
    assert ci_eval.config_diff({"a": 1, "b": 2}, {"a": 1, "b": 3, "c": 4}) == {
        "b": {"baseline": 2, "now": 3}
    }


def test_run_writes_a_report_and_exits_on_regression(monkeypatch, tmp_path):
    ids = [f"id{i}" for i in range(10)]
    monkeypatch.setattr(
        ci_eval, "load_cases", lambda split: [EvalCase(i, "D", "q", "g", [1], ["e"]) for i in ids]
    )
    monkeypatch.setattr(ci_eval, "get_store", lambda: None)

    def fake_run(cases, concurrency):
        return [
            QuestionRecord(
                id=c.id,
                doc_name="D",
                question="q",
                gold_answer="g",
                answer="a",
                retrieved_pages=[1],
                correct=n < correct_count,
                judge_reason=None,
                page_hit=True,
                evidence_hit=True,
                refusal=False,
                distinct_pages=1,
                context_chars=1,
                latency_ms=1.0,
                error=None,
                cost_usd=0.001,
            )  # fmt: skip
            for n, c in enumerate(cases)
        ]

    monkeypatch.setattr(ci_eval, "run_cases", fake_run)
    baseline = {
        "source": "s",
        "config": {},
        "question_ids": ids,
        "baseline_accuracy": 0.7,
        "max_drop": 0.2,
    }
    out = tmp_path / "ci.json"
    correct_count = 5
    assert ci_eval.run(baseline, 4, out) == 0
    report = json.loads(out.read_text())
    assert report["passed"] and report["accuracy"] == 0.5
    assert report["answer_cost_usd"] == pytest.approx(0.01) and len(report["records"]) == 10
    correct_count = 4
    assert ci_eval.run(baseline, 4, out) == 1


def test_run_refuses_unknown_question_ids(monkeypatch, tmp_path):
    monkeypatch.setattr(ci_eval, "load_cases", lambda split: [])
    baseline = {"question_ids": ["nope"], "config": {}, "baseline_accuracy": 1, "max_drop": 0}
    assert ci_eval.run(baseline, 1, tmp_path / "x.json") == 2


def test_committed_baseline_matches_the_rule():
    from stockdesk.data import ROOT

    committed = json.loads(ci_eval.BASELINE.read_text())
    source = json.loads((ROOT / committed["source"]).read_text())
    assert committed == ci_eval.make_baseline(source, committed["source"], committed["max_drop"])
