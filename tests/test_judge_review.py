"""Consistency check, review sheet and comparisons over re-judged verdicts (evals.judge_review)."""

import csv
import json

import pytest

from stockdesk.evals import judge_review


def record(qid: str, answer: str, correct: bool) -> dict:
    return {
        "id": qid,
        "question": f"question {qid}",
        "gold_answer": "42",
        "answer": answer,
        "correct": correct,
        "error": None,
    }


def verdict(qid: str, correct: bool) -> dict:
    return {"id": qid, "correct": correct, "reason": f"reason {correct}", "error": None}


@pytest.fixture
def files(tmp_path, monkeypatch):
    """Two results files with their v2 verdicts, in a temporary results directory."""
    vdir = tmp_path / "judge_v2"
    vdir.mkdir()
    monkeypatch.setattr(judge_review, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(judge_review, "VERDICTS_DIR", vdir)
    monkeypatch.setattr(judge_review, "DRAFT_LABELS", tmp_path / "judge_labels_draft.csv")
    monkeypatch.setattr(judge_review, "REVIEW_CSV", tmp_path / "judge_review.csv")

    def write(name, runs, verdicts):
        (tmp_path / f"{name}.json").write_text(
            json.dumps({"name": name, "runs": [{"records": r} for r in runs]})
        )
        (vdir / f"{name}.json").write_text(json.dumps({"runs": verdicts}))

    # q1: the same answer in all three runs, but one v2 verdict differs (inconsistent)
    # q2: answers differ a lot; different verdicts are fine
    write(
        "A",
        [
            [record("q1", "Answer: $5,466 million", True), record("q2", "Answer: yes", False)],
            [
                record("q1", "Answer: $5,466 million", True),
                record("q2", "It went down. Answer: no", True),
            ],
            [record("q1", "answer:  $5,466 million", True), record("q2", "Answer: yes", False)],
        ],
        [
            [verdict("q1", True), verdict("q2", False)],
            [verdict("q1", True), verdict("q2", True)],
            [verdict("q1", False), verdict("q2", False)],
        ],
    )
    write(
        "B",
        [[record("q1", "Answer: $5,466 million", False), record("q2", "Answer: yes", True)]] * 3,
        [[verdict("q1", True), verdict("q2", True)]] * 3,
    )
    return tmp_path


def test_consistency_finds_identical_answers_with_different_verdicts(files):
    records = [r for n in ("A", "B") for r in judge_review.graded(n)]
    found = judge_review.inconsistencies(records)
    # q1 run 3 of A is wrong where every identical copy is right; "Answer: yes" for q2 is
    # wrong in A and right in B
    assert {(f["id"], f["wrong"]) for f in found} == {
        ("q1", "A:run3"),
        ("q2", "A:run1"),
        ("q2", "A:run3"),
    }
    assert all(f["similarity"] >= judge_review.NEAR for f in found)
    counts = judge_review.pair_counts(records)
    assert counts["within_file"] >= 4 and counts["across_files"] >= 9


def test_review_sheet_holds_disagreements_and_hides_the_verdict(files):
    draft = [
        {"id": "A:run1:q1", "human_label": "true", "note": "ok"},  # agrees with v2
        {"id": "A:run3:q1", "human_label": "true", "note": ""},  # v2 says wrong: disagreement
        {"id": "B:run1:q2", "human_label": "false", "note": "check"},  # disagreement
        {"id": "A:run2:q2", "human_label": "", "note": ""},  # unlabeled: skipped
    ]
    rows = judge_review.review_rows(draft)
    assert {r["id"] for r in rows} == {"A:run3:q1", "B:run1:q2", "A:run1:q1"}
    assert set(rows[0]) == {
        "id",
        "question",
        "gold",
        "final_answer",
        "draft_label",
        "note",
        "human_label",
    }
    assert all(r["human_label"] == "" for r in rows)


def test_review_command_writes_the_csv_only_when_draft_labels_exist(files, capsys):
    assert judge_review.main(["review"]) == 0
    assert "does not exist" in capsys.readouterr().out
    with (files / "judge_labels_draft.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "human_label", "note"])
        writer.writeheader()
        writer.writerow({"id": "A:run3:q1", "human_label": "true", "note": ""})
    judge_review.main(["review"])
    rows = list(csv.DictReader((files / "judge_review.csv").open()))
    assert [r["id"] for r in rows] == ["A:run3:q1"] and "verdict" not in rows[0]


def test_scores_use_the_chosen_verdict(files):
    assert judge_review.scores("A", "v1") == {"q1": 1.0, "q2": pytest.approx(1 / 3)}
    assert judge_review.scores("A", "v2") == {
        "q1": pytest.approx(2 / 3),
        "q2": pytest.approx(1 / 3),
    }
    assert judge_review.rejudged_names() == ["A", "B"]
