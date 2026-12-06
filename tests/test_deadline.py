"""stockdesk.deadline: a total deadline for blocking calls."""

import threading
import time

import pytest

from stockdesk.deadline import DeadlineExceeded, call_with_deadline


def test_returns_the_value_of_a_fast_call():
    assert call_with_deadline(lambda: 42, 5) == 42


def test_reraises_the_call_s_own_error():
    def boom():
        raise ValueError("bad")

    with pytest.raises(ValueError, match="bad"):
        call_with_deadline(boom, 5)


def test_gives_up_on_a_call_that_never_returns():
    never = threading.Event()
    start = time.monotonic()
    with pytest.raises(DeadlineExceeded, match="judge call did not finish within 0.2 s"):
        call_with_deadline(never.wait, 0.2, "judge call")
    assert time.monotonic() - start < 2
    never.set()


def test_a_stalled_question_is_recorded_not_hung(monkeypatch):
    from stockdesk.evals import runner
    from stockdesk.evals.dataset import EvalCase

    settings = runner.get_settings().model_copy(
        update={"answer_mode": "rag", "cli_call_deadline_s": 0.2}
    )
    monkeypatch.setattr(runner, "get_settings", lambda: settings)
    never = threading.Event()
    monkeypatch.setattr(runner.rag, "answer", lambda q, d: never.wait())
    record = runner.evaluate_case(EvalCase("q1", "DOC", "Revenue?", "42", [], []))
    assert record.error is not None and "did not finish within 0.2 s" in record.error
    never.set()
