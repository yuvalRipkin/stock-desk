"""LLM judge: is a RAG answer correct against the FinanceBench gold answer?"""

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from stockdesk.answer_format import is_refusal
from stockdesk.config import get_settings
from stockdesk.prompts import JUDGE_PROMPTS

# The judge's prompt version, recorded in results files and beside re-judged verdicts.
#   1: prompts.JUDGE_PROMPT, every results file up to 025.
#   2: prompts.JUDGE_PROMPT_V2: figures equal up to rounding, units or format; yes/no and
#      judgment questions need the same conclusion and no materially wrong supporting figure.
#   3: prompts.JUDGE_PROMPT_V3: v2, plus: a yes/no answer with the correct conclusion is
#      correct without a supporting figure the question did not ask for (a wrong one still
#      makes it incorrect).
JUDGE_VERSION = 3


class Verdict(BaseModel):
    correct: bool = Field(description="Whether the candidate answer is correct.")
    reason: str = Field(description="One sentence explaining the verdict.")


REFUSAL_VERDICT = Verdict(correct=False, reason="The answer is a refusal.")


def judge(question: str, gold_answer: str, answer: str, version: int = JUDGE_VERSION) -> Verdict:
    """Grade `answer` against `gold_answer` with JUDGE_MODEL and judge prompt `version`.

    Refusals are graded incorrect without calling the LLM, so they are free and deterministic.
    """
    return judge_with_usage(question, gold_answer, answer, version)[0]


def judge_with_usage(
    question: str, gold_answer: str, answer: str, version: int = JUDGE_VERSION
) -> tuple[Verdict, dict[str, int]]:
    """judge(), plus the call's token usage (zeros for a refusal, which makes no call)."""
    zero = {"input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0}
    if is_refusal(answer):
        return REFUSAL_VERDICT, zero

    settings = get_settings()
    llm = ChatOpenAI(
        model=settings.judge_model, temperature=0, **settings.openai_client_options()
    ).with_structured_output(Verdict, include_raw=True)
    out = llm.invoke(
        [
            SystemMessage(JUDGE_PROMPTS[version]),
            HumanMessage(
                f"Question: {question}\n\nGold answer: {gold_answer}\n\nCandidate answer: {answer}"
            ),
        ]
    )
    verdict = out["parsed"]
    if not isinstance(verdict, Verdict):
        raise ValueError(f"unreadable judge reply: {out.get('parsing_error')}")
    usage: dict[str, Any] = dict(getattr(out["raw"], "usage_metadata", None) or {})
    return verdict, {
        "input_tokens": usage.get("input_tokens", 0),
        "output_tokens": usage.get("output_tokens", 0),
        "cache_read_tokens": (usage.get("input_token_details") or {}).get("cache_read", 0),
    }
