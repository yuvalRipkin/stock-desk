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
