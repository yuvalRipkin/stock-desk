import csv
import json

import pytest

from stockdesk.evals import judge_validation as jv


def results(records_per_run: list[list[tuple[str, bool, bool]]]) -> dict:
    """runs of (id, correct, refusal) records."""
    return {
        "runs": [
            {
                "records": [
                    {
                        "id": qid,
                        "question": f"q {qid}",
                        "gold_answer": "gold",
                        "answer": "ans",
                        "correct": correct,
                        "refusal": refusal,
                        "error": None,
                    }
                    for qid, correct, refusal in run
                ]
            }
            for run in records_per_run
        ]
    }


def source(n_questions: int, prefix: str) -> dict:
    # each question: correct in run 1, wrong in run 2; plus one refusal (never eligible)
    run1 = [(f"{prefix}{i}", True, False) for i in range(n_questions)]
    run2 = [(f"{prefix}{i}", False, False) for i in range(n_questions)]
    return results([run1 + [("ref", False, True)], run2])


def test_eligible_skips_refusals_and_keeps_one_run_per_question_and_verdict():
    import random

    pools = jv.eligible("A", source(3, "a"), random.Random(0))
    assert len(pools[True]) == 3 and len(pools[False]) == 3
    assert all("ref" not in r["id"] for r in pools[True] + pools[False])
    assert {r["judge_verdict"] for r in pools[False]} == {"false"}


def test_allocate_is_proportional_and_sums_to_total():
    assert jv.allocate(40, {"a": 35, "b": 9}) == {"a": 32, "b": 8}
    assert sum(jv.allocate(40, {"a": 91, "b": 29}).values()) == 40
    with pytest.raises(ValueError):
        jv.allocate(10, {"a": 3, "b": 2})


def test_sample_is_stratified_deterministic_and_has_the_columns():
    sources = {"A": source(30, "a"), "B": source(10, "b")}
    rows = jv.sample(sources, n=20, seed=0)
    assert rows == jv.sample(sources, n=20, seed=0)
    assert sum(r["judge_verdict"] == "true" for r in rows) == 10
    assert len({r["id"] for r in rows}) == 20
    assert all(r["human_label"] == "" for r in rows)
    assert set(rows[0]) == set(jv.COLUMNS)


def test_parse_label():
    assert jv.parse_label(" True ") is True
    assert jv.parse_label("incorrect") is False
    assert jv.parse_label("") is None
    with pytest.raises(ValueError):
        jv.parse_label("maybe")


def test_cohen_kappa_known_values():
    assert jv.cohen_kappa([(True, True), (False, False)]) == pytest.approx(1.0)
    # 20 pairs: agreement 0.7, both raters 50% true -> kappa (0.7 - 0.5) / 0.5 = 0.4
    pairs = [(True, True)] * 7 + [(False, False)] * 7 + [(True, False)] * 3 + [(False, True)] * 3
    assert jv.cohen_kappa(pairs) == pytest.approx(0.4)
    assert jv.cohen_kappa([(True, True)] * 3) is None


def row(i: int, judge: str, human: str) -> dict:
    return {"id": f"013_test_final:run1:q{i}", "question": "q", "gold_answer": "g",
            "model_answer": "a", "judge_verdict": judge, "human_label": human}  # fmt: skip


def test_score_reports_confusion_and_precision():
    rows = [row(1, "true", "true"), row(2, "true", "false"), row(3, "false", "false")]
    report = jv.score(rows)
    assert report["n"] == 3
    assert report["agreement"] == pytest.approx(2 / 3)
    assert report["confusion"] == {
        "human_true_judge_true": 1,
        "human_true_judge_false": 0,
        "human_false_judge_true": 1,
        "human_false_judge_false": 1,
    }
    assert report["judge_correct_precision"] == pytest.approx(0.5)
    assert report["judge_incorrect_precision"] == 1.0
    assert report["disagreements"] == [
        {"id": "013_test_final:run1:q2", "human": False, "judge": True}
    ]
    assert set(report["by_source"]) == {"013_test_final"}


def test_score_refuses_unlabeled_rows_unless_partial():
    rows = [row(1, "true", "true"), row(2, "false", "")]
    with pytest.raises(ValueError, match="no human_label"):
        jv.score(rows)
    assert jv.score(rows, allow_partial=True)["unlabeled"] == 1


def test_score_command_writes_json(tmp_path):
    path, out = tmp_path / "v.csv", tmp_path / "v.json"
    jv.write_csv([row(1, "true", "true"), row(2, "false", "true")], path)
    assert jv.main(["score", "--csv", str(path), "--out", str(out)]) == 0
    report = json.loads(out.read_text())
    assert report["n"] == 2 and report["agreement"] == 0.5 and report["csv_sha256"]


def test_written_csv_round_trips(tmp_path):
    path = tmp_path / "v.csv"
    rows = [row(1, "true", "") | {"model_answer": 'has "quotes", commas\nand newlines'}]
    jv.write_csv(rows, path)
    with path.open(newline="") as f:
        assert list(csv.DictReader(f)) == rows
