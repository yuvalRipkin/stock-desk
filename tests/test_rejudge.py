"""Re-judging stored answers (evals.rejudge): fake judge, a temporary results directory."""

import json

import pytest

from stockdesk.evals import rejudge
from stockdesk.evals.judge import Verdict


def record(qid: str, answer: str | None, correct: bool, error: str | None = None) -> dict:
    return {
        "id": qid,
        "question": f"q {qid}",
        "gold_answer": "42",
        "answer": answer,
        "correct": correct,
        "refusal": False,
        "error": error,
    }


@pytest.fixture
def results_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(rejudge, "RESULTS_DIR", tmp_path)
    runs = [
        {
            "records": [
                record("a", "42", False),
                record("b", "41", True),
                record("c", None, False, "boom"),
            ]
        },
        {
            "records": [
                record("a", "42.0", False),
                record("b", "41", True),
                record("c", "Not found in the filing.", False),
            ]
        },
        {"records": [record("a", "42", True), record("b", "41", False), record("c", "7", False)]},
    ]
    source = tmp_path / "016_agent.json"
    source.write_text(json.dumps({"name": "016_agent", "split": "dev", "runs": runs}))
    (tmp_path / "routing_all.json").write_text(json.dumps({"records": []}))  # not an eval file
    calls = []

    def fake_judge(question, gold, answer, version):
        calls.append(answer)
        correct = answer.startswith("42")
        usage = {"input_tokens": 1000, "output_tokens": 50, "cache_read_tokens": 0}
        return Verdict(correct=correct, reason="r"), usage

    monkeypatch.setattr(rejudge, "judge_with_usage", fake_judge)
    return tmp_path, source, calls


def test_rejudge_writes_beside_and_never_touches_the_source(results_dir):
    tmp, source, calls = results_dir
    before = source.read_bytes()
    assert rejudge.eval_files() == [source]
    assert rejudge.main(["--version", "2", "--concurrency", "2"]) == 0
    assert source.read_bytes() == before
    out = json.loads((tmp / "judge_v2" / "016_agent.json").read_text())
    assert out["judge_version"] == 2 and out["source_sha256"]
    # the errored record makes no call; the refusal goes through judge_with_usage (free there)
    assert sorted(calls) == ["41", "41", "41", "42", "42", "42.0", "7", "Not found in the filing."]
    s = out["summary"]
    assert s["accuracy_v1"] == pytest.approx((1 / 3 + 1 / 3 + 1 / 3) / 3)
    assert s["accuracy_v2"] == pytest.approx(1 / 3)
    assert s["questions_flipped"] == {"now_correct": ["a"], "now_wrong": ["b"]}
    assert s["records"] == 9 and s["input_tokens"] == 8000
    assert out["runs"][0][2]["reason"] == "no answer (errored record)"


def test_rejudge_skips_files_already_done(results_dir, capsys):
    rejudge.main([])
    rejudge.main([])
    assert "already re-judged" in capsys.readouterr().out


def test_is_yes_no():
    assert rejudge.is_yes_no("Does AMD have a healthy liquidity profile?")
    assert rejudge.is_yes_no("  Has Boeing reported any legal battles?")
    assert not rejudge.is_yes_no("What is the FY2022 capex for 3M?")
    assert not rejudge.is_yes_no("Doesn't matter")  # apostrophe: not the auxiliary alone


def test_base_mode_rejudges_only_yes_no_questions(results_dir):
    tmp, source, calls = results_dir
    rejudge.main(["--version", "2"])
    calls.clear()
    # make question b a yes/no question in the source; v2 verdicts stay as recorded
    data = json.loads(source.read_text())
    for run in data["runs"]:
        for r in run["records"]:
            if r["id"] == "b":
                r["question"] = "Did revenue grow?"
    source.write_text(json.dumps(data))
    assert rejudge.main(["--version", "3", "--base", "2"]) == 0
    assert calls == ["41", "41", "41"]  # only b's three answers
    out = json.loads((tmp / "judge_v3" / "016_agent.json").read_text())
    rows = [row for run in out["runs"] for row in run]
    assert {r["id"] for r in rows if r["rejudged"]} == {"b"}
    carried = [r for r in rows if not r["rejudged"]]
    assert all(r["correct"] == r["correct_v2"] and r["input_tokens"] == 0 for r in carried)
    assert out["summary"]["records_rejudged"] == 3 and out["base_version"] == 2
