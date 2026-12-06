"""Read the parts of a model's answer that both the service and the evals rely on.

The answer prompts ask for a final "Answer:" line, page citations as "(page 12)", and, when the
filing lacks the facts, the refusal phrase alone. These parsers are shared so that the HTTP
service and the eval metrics read an answer the same way. Pure functions: no I/O.
"""

import re
import string

from stockdesk.prompts import REFUSAL_PHRASE

REFUSAL = REFUSAL_PHRASE.lower()
# A final "Answer:" line, also in markdown ("**Answer:**", "- Answer:"); group 1 is its text.
FINAL_ANSWER_LINE = re.compile(r"^[\s*_#>-]*answer[\s*_]*:[\s*_]*(.*)$", re.I)
# Page citations: "page 12", "pages 12, 14", "pages 12 and 14", "pp. 47-48", "page 5; page 9".
CITATION = re.compile(
    r"\b(?:pages?|pp?\.)\s*(\d{1,4}(?:\s*(?:,|and|&|-|–|to)\s*\d{1,4}(?![\d,.]\d))*)", re.I
)


def _is_refusal_phrase(text: str) -> bool:
    """True if text is only the refusal phrase (case, whitespace, end punctuation ignored)."""
    return " ".join(text.lower().split()).rstrip(string.punctuation + " ") == REFUSAL


def _final_line(answer: str) -> re.Match[str] | None:
    lines = [line for line in answer.splitlines() if line.strip()]
    return FINAL_ANSWER_LINE.match(lines[-1]) if lines else None


def is_refusal(answer: str) -> bool:
    """True if the answer is only the refusal phrase, or ends with an "Answer:" line that is.

    A hedged answer (a real answer that also says "Not found in the filing") is not a refusal:
    the judge grades its substantive part.
    """
    if _is_refusal_phrase(answer):
        return True
    final = _final_line(answer)
    return final is not None and _is_refusal_phrase(final.group(1))


def final_answer(answer: str) -> str | None:
    """The text of the answer's last "Answer:" line, the refusal phrase, or None."""
    if is_refusal(answer):
        return REFUSAL_PHRASE
    final = _final_line(answer)
    return final.group(1).strip() if final else None


def cited_pages(answer: str) -> tuple[list[int], list[tuple[int, int]]]:
    """The pages the answer cites (in order, once each) and the character spans of the citations."""
    pages: list[int] = []
    spans = []
    for m in CITATION.finditer(answer):
        spans.append(m.span(1))
        for part in re.split(r"\s*(?:,|and|&)\s*", m.group(1)):
            bounds = [int(x) for x in re.split(r"\s*(?:-|–|to)\s*", part) if x]
            if len(bounds) == 2 and 0 <= bounds[1] - bounds[0] <= 10:
                bounds = list(range(bounds[0], bounds[1] + 1))
            pages += [p for p in bounds if p not in pages]
    return pages, spans
