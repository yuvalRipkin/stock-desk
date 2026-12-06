"""Tests for answer parsing shared by the service and the evals. Pure: no I/O."""

import pytest

from stockdesk.answer_format import cited_pages, final_answer, is_refusal
from stockdesk.prompts import REFUSAL_PHRASE

# is_refusal


def test_is_refusal_exact():
    assert is_refusal("Not found in the filing.")


def test_is_refusal_case_insensitive():
    assert is_refusal("NOT FOUND IN THE FILING")


def test_is_refusal_ignores_whitespace_and_end_punctuation():
    assert is_refusal("  Not found\nin the filing!  ")
    assert is_refusal('"Not found in the filing."') is False  # judge grades it instead


def test_hedged_answer_is_not_a_refusal():
    answer = "Customer deposits were the largest liability in 2022. Not found in the filing."
    assert not is_refusal(answer)


def test_refusal_followed_by_explanation_is_not_a_refusal():
    assert not is_refusal("Not found in the filing. The excerpts do not include the balance sheet.")


def test_phrase_inside_a_real_answer_is_not_a_refusal():
    assert not is_refusal("I checked the excerpts, but this is not found in the filing, sorry.")
    assert not is_refusal("0 (Not found in the filing.)")


def test_is_refusal_normal_answer():
    assert not is_refusal("Total net revenue in 2022 was $23.601 billion (page 47).")


# is_refusal: final "Answer:" line (metrics v3)

STEPS = "Figures:\n- The context has no legal proceedings section (pages 1, 2).\n\n"


@pytest.mark.parametrize(
    "final",
    [
        "Answer: Not found in the filing.",
        "**Answer:** Not found in the filing.",
        "**Answer**: not found in the filing",
        "- Answer: **Not found in the filing.**",
    ],
)
def test_final_answer_line_with_only_the_phrase_is_a_refusal(final: str):
    assert is_refusal(STEPS + final)


def test_final_answer_line_with_content_is_not_a_refusal():
    assert not is_refusal(
        STEPS + "Answer: No. Not found in the filing for FY2021, but FY2022 is $5M."
    )
    assert not is_refusal(STEPS + "Answer: $9,068 million (pages 61, 63).")


def test_refusal_phrase_on_a_final_line_without_answer_label_is_hedged():
    # a partial answer that ends by saying the rest is missing: the judge grades it
    assert not is_refusal("FY2023 acquisitions: Czech plant (page 63).\nNot found in the filing.")


def test_answer_line_that_is_not_last_does_not_count():
    assert not is_refusal("Answer: Not found in the filing.\nActually, revenue was $5M (page 2).")


def test_answer_line_alone_is_a_refusal():
    assert is_refusal("Answer: Not found in the filing.")


# final_answer


def test_final_answer_is_the_last_answer_line():
    assert (
        final_answer("Figures...\n**Answer:** $23.6 billion (page 47)") == "$23.6 billion (page 47)"
    )


def test_final_answer_of_a_refusal_is_the_refusal_phrase():
    assert final_answer("Not found in the filing.") == REFUSAL_PHRASE


def test_final_answer_is_none_without_an_answer_line():
    assert final_answer("Revenue was $5M (page 2).") is None


# cited_pages


def test_cited_pages_parses_ranges_and_lists():
    pages, _ = cited_pages("(page 3) and (pages 47-49, 52 and 60); see p. 7")

    assert pages == [3, 47, 48, 49, 52, 60, 7]
