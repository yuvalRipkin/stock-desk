import json

import pytest

from stockdesk.evals import stats


def results(scores: dict[str, list[bool]], split: str = "dev") -> dict:
    """A results dict with one record per question per run; scores[id][run] is correct."""
    n_runs = len(next(iter(scores.values())))
    runs = []
    for i in range(n_runs):
        records = [
            {"id": q, "correct": v[i], "page_hit": v[i], "evidence_hit": False, "refusal": False}
            for q, v in scores.items()
        ]
        runs.append({"records": records})
    return {"split": split, "runs": runs}


def test_per_question_is_mean_over_runs():
    r = results({"a": [True, True, False], "b": [False, False, False]})
    assert stats.per_question(r) == {"a": pytest.approx(2 / 3), "b": 0.0}


def test_per_question_rejects_unknown_metric():
    with pytest.raises(ValueError, match="unknown metric"):
        stats.per_question(results({"a": [True]}), "accuracy")


def test_bootstrap_ci_is_deterministic_and_contains_the_mean():
    values = [1.0] * 20 + [0.0] * 10
    lo, hi = stats.bootstrap_ci(values)
    assert stats.bootstrap_ci(values) == (lo, hi)
    assert lo < 2 / 3 < hi
    assert 0.45 < lo and hi < 0.85


def test_bootstrap_ci_of_constant_values_is_a_point():
    assert stats.bootstrap_ci([0.5] * 10) == (0.5, 0.5)


def test_mcnemar_exact_known_values():
    a = {str(i): False for i in range(6)}
    b = {str(i): True for i in range(6)}
    assert stats.mcnemar_exact(a, b) == (0, 6, pytest.approx(2 / 64))
    assert stats.mcnemar_exact(a, a) == (0, 0, 1.0)
    # 1 vs 1 discordant: p = 2 * (C(2,0) + C(2,1)) / 4 capped at 1
    assert stats.mcnemar_exact({"x": True, "y": False}, {"x": False, "y": True})[2] == 1.0


def test_majority_tie_is_false():
    assert stats.majority({"a": 0.5, "b": 2 / 3, "c": 1 / 3}) == {
        "a": False,
        "b": True,
        "c": False,
    }


def test_compare_counts_up_down_and_diff():
    a = {"q1": 0.0, "q2": 1.0, "q3": 1 / 3, "q4": 1.0}
    b = {"q1": 1.0, "q2": 1.0, "q3": 0.0, "q4": 1.0}
    c = stats.compare(a, b)
    # majority of runs: q1 wrong -> right (up); q3 was already wrong in A (1/3), so not down,
    # though its mean fell; the bootstrap still sees it
    assert (c.up, c.down, c.n) == (1, 0, 4)
    assert c.diff == pytest.approx((1 - 1 / 3) / 4)
    assert c.ci[0] <= c.diff <= c.ci[1]


def outcomes(up: int, down: int) -> tuple[dict[str, bool], dict[str, bool]]:
    """Majority outcomes for A and B with `up` questions only B gets, `down` only A gets."""
    a = {f"u{i}": False for i in range(up)} | {f"d{i}": True for i in range(down)}
    return a, {q: not v for q, v in a.items()}


@pytest.mark.parametrize(("up", "down", "p"), [(1, 10, 0.0117), (8, 2, 0.109), (10, 1, 0.0117)])
def test_mcnemar_exact_from_up_down_counts(up, down, p):
    a, b = outcomes(up, down)
    assert stats.mcnemar_exact(a, b) == (down, up, pytest.approx(p, abs=5e-4))


def test_compare_p_value_is_reproducible_from_up_down():
    a, b = outcomes(1, 10)
    c = stats.compare({q: float(v) for q, v in a.items()}, {q: float(v) for q, v in b.items()})
    assert (c.up, c.down) == (1, 10)
    assert c.p_value == pytest.approx(0.0117, abs=5e-4)


def test_compare_identical_is_zero():
    a = {"q1": 1.0, "q2": 0.0}
    c = stats.compare(a, a)
    assert c.diff == 0 and c.ci == (0.0, 0.0) and c.p_value == 1.0


def test_compare_rejects_different_questions():
    with pytest.raises(stats.QuestionMismatch):
        stats.compare({"a": 1.0}, {"b": 1.0})


def test_question_cis_has_every_rate():
    cis = stats.question_cis(results({"a": [True, False], "b": [True, True]}))
    assert set(cis) == {"accuracy", "page_hit_rate", "evidence_hit_rate", "refusal_rate"}
    assert cis["accuracy"]["mean"] == pytest.approx(0.75)
    assert cis["accuracy"]["ci_low"] <= 0.75 <= cis["accuracy"]["ci_high"]


def test_main_compares_two_files(tmp_path, capsys):
    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    a.write_text(json.dumps(results({"q1": [False, False], "q2": [True, True]})))
    b.write_text(json.dumps(results({"q1": [True, True], "q2": [True, True]})))
    assert stats.main([str(a), str(b)]) == 0
    out = capsys.readouterr().out
    assert "b − a: +50.0 points" in out
    assert "questions up 1, down 0 (majority of runs)" in out
    assert "run-to-run std" in out


def test_main_refuses_different_questions(tmp_path, capsys):
    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    a.write_text(json.dumps(results({"q1": [True]})))
    b.write_text(json.dumps(results({"q2": [True]})))
    assert stats.main([str(a), str(b)]) == 1
    assert "different questions" in capsys.readouterr().err
