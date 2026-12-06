"""LLM judge: is a RAG answer correct against the FinanceBench gold answer?"""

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
JUDGE_VERSION = 2


class Verdict(BaseModel):
    correct: bool = Field(description="Whether the candidate answer is correct.")
    reason: str = Field(description="One sentence explaining the verdict.")


REFUSAL_VERDICT = Verdict(correct=False, reason="The answer is a refusal.")


def judge(question: str, gold_answer: str, answer: str, version: int = JUDGE_VERSION) -> Verdict:
    """Grade `answer` against `gold_answer` with JUDGE_MODEL and judge prompt `version`.

    Refusals are graded incorrect without calling the LLM, so they are free and deterministic.
    """
    if is_refusal(answer):
        return REFUSAL_VERDICT

    settings = get_settings()
    llm = ChatOpenAI(
        model=settings.judge_model, temperature=0, **settings.openai_client_options()
    ).with_structured_output(Verdict)
    verdict = llm.invoke(
        [
            SystemMessage(JUDGE_PROMPTS[version]),
            HumanMessage(
                f"Question: {question}\n\nGold answer: {gold_answer}\n\nCandidate answer: {answer}"
            ),
        ]
    )
    assert isinstance(verdict, Verdict)  # with_structured_output(Verdict)
    return verdict
