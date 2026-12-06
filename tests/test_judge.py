"""Tests for the LLM judge. The chat model is mocked: no real LLM calls."""

from unittest.mock import MagicMock

import pytest

from stockdesk.evals import judge as judge_module
from stockdesk.evals.judge import Verdict, judge
from stockdesk.prompts import REFUSAL_PHRASE

QUESTION = "What was AMD's total revenue in FY2022?"
GOLD = "$23,601 million"
ANSWER = "Total net revenue in 2022 was $23.601 billion (page 47)."


@pytest.fixture
def chat_model(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Replace ChatOpenAI in the judge module; returns the structured-output runnable mock."""
    chat_cls = MagicMock()
    structured = chat_cls.return_value.with_structured_output.return_value
    structured.invoke.return_value = raw_reply(Verdict(correct=True, reason="Same number."))
    monkeypatch.setattr(judge_module, "ChatOpenAI", chat_cls)
    return structured


def raw_reply(verdict: Verdict) -> dict:
    """with_structured_output(..., include_raw=True)'s reply, with token usage."""
    from langchain_core.messages import AIMessage

    raw = AIMessage(
        content="{}",
        usage_metadata={
            "input_tokens": 900,
            "output_tokens": 40,
            "total_tokens": 940,
            "input_token_details": {"cache_read": 100},
        },
    )
    return {"raw": raw, "parsed": verdict, "parsing_error": None}


def prompt_text(structured: MagicMock) -> str:
    messages = structured.invoke.call_args.args[0]
    return "\n".join(m.content for m in messages)


def test_prompt_contains_question_gold_and_answer(chat_model: MagicMock) -> None:
    judge(QUESTION, GOLD, ANSWER)

    text = prompt_text(chat_model)
    assert QUESTION in text
    assert GOLD in text
    assert ANSWER in text


def test_returns_mocked_verdict_unchanged(chat_model: MagicMock) -> None:
    expected = Verdict(correct=False, reason="Different number.")
    chat_model.invoke.return_value = raw_reply(expected)

    assert judge(QUESTION, GOLD, ANSWER) is expected


def test_uses_structured_output(chat_model: MagicMock) -> None:
    judge(QUESTION, GOLD, ANSWER)

    chat_cls = judge_module.ChatOpenAI
    chat_cls.return_value.with_structured_output.assert_called_once_with(Verdict, include_raw=True)


def test_refusal_short_circuits_without_llm(chat_model: MagicMock) -> None:
    verdict = judge(QUESTION, GOLD, f"{REFUSAL_PHRASE}.")

    assert verdict.correct is False
    chat_model.invoke.assert_not_called()
    judge_module.ChatOpenAI.assert_not_called()


def test_hedged_answer_is_judged_not_short_circuited(chat_model: MagicMock) -> None:
    hedged = f"Customer deposits were the largest liability. {REFUSAL_PHRASE}."

    judge(QUESTION, GOLD, hedged)

    chat_model.invoke.assert_called_once()
    assert hedged in prompt_text(chat_model)


def test_judge_prompt_grades_the_substantive_part_of_hedged_answers() -> None:
    from stockdesk.prompts import JUDGE_PROMPT

    assert "only says it was not found is incorrect" in JUDGE_PROMPT
    assert "judge the substantive answer" in JUDGE_PROMPT


def test_judge_v1_and_v2_prompts_are_unchanged_and_v3_is_the_default(chat_model: MagicMock) -> None:
    import hashlib

    from stockdesk.evals.judge import JUDGE_VERSION
    from stockdesk.prompts import JUDGE_PROMPT, JUDGE_PROMPT_V3

    # v1 graded every results file up to 025; it must stay byte for byte what it was
    sha = hashlib.sha256(JUDGE_PROMPT.encode()).hexdigest()
    assert sha == V1_JUDGE_PROMPT_SHA256
    assert JUDGE_VERSION == 3
    judge(QUESTION, GOLD, ANSWER)
    assert JUDGE_PROMPT_V3 in prompt_text(chat_model)
    judge(QUESTION, GOLD, ANSWER, version=1)
    assert JUDGE_PROMPT in prompt_text(chat_model)


def test_v2_prompt_states_the_format_and_judgment_rules() -> None:
    from stockdesk.prompts import JUDGE_PROMPT_V2

    for rule in ('"0.0142" = "1.42%"', '"approximately"', "materially wrong", "Yes/no"):
        assert rule in JUDGE_PROMPT_V2


V1_JUDGE_PROMPT_SHA256 = "a1d58d0001f0292cce93e53e7dffe61da153cb2a1f51159e31deae808ed1fb1e"


def test_judge_with_usage_reports_tokens(chat_model: MagicMock) -> None:
    from stockdesk.evals.judge import judge_with_usage

    verdict, usage = judge_with_usage(QUESTION, GOLD, ANSWER)
    assert verdict.correct is True
    assert usage == {"input_tokens": 900, "output_tokens": 40, "cache_read_tokens": 100}
    refusal, none = judge_with_usage(QUESTION, GOLD, f"{REFUSAL_PHRASE}.")
    assert refusal.correct is False and none["input_tokens"] == 0


def test_unreadable_judge_reply_raises(chat_model: MagicMock) -> None:
    chat_model.invoke.return_value = {"raw": None, "parsed": None, "parsing_error": "bad json"}
    with pytest.raises(ValueError, match="bad json"):
        judge(QUESTION, GOLD, ANSWER)


def test_v3_adds_the_yes_no_rule_to_v2() -> None:
    from stockdesk.prompts import JUDGE_PROMPT_V2, JUDGE_PROMPT_V3

    rule = "without a supporting figure the question did not ask for"
    assert rule in JUDGE_PROMPT_V3 and rule not in JUDGE_PROMPT_V2
    assert (
        JUDGE_PROMPT_V3.replace(
            " A yes/no answer with the correct conclusion is correct even\n  without a supporting "
            "figure the question did not ask for; a wrong supporting figure makes it\n  incorrect.",
            "",
        )
        == JUDGE_PROMPT_V2
    )
