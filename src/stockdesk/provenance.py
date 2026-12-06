"""Where each figure in an answer came from: XBRL facts, market data, filing text, a calculation
or the question itself, as far as it can be traced.

A figure is traced the way evals.groundedness traces it (same number extraction and rounding /
unit tolerance): it belongs to the first source, in SOURCE_ORDER, whose text contains it. A
figure no source contains is "unverified" (the model's own arithmetic, or invented).
"""

import re
from dataclasses import dataclass
from typing import Literal

from stockdesk.evals.groundedness import Source, answer_figures

SourceKind = Literal["xbrl", "market_data", "filing_text", "calculation", "question", "unverified"]
# digits that are labels, not figures: ISO dates, accession numbers, doc_names
NOT_FIGURES = re.compile(
    r"\b\d{4}-\d{2}-\d{2}\b|\b\d{10}-\d{2}-\d{6}\b|\b[A-Za-z0-9]+_[A-Za-z0-9_.-]+\b"
)
# structured sources first: a revenue figure in both an XBRL fact and a page is credited to XBRL
SOURCE_ORDER: list[SourceKind] = ["xbrl", "market_data", "filing_text", "calculation", "question"]


@dataclass(frozen=True)
class Evidence:
    kind: SourceKind
    label: str  # e.g. "AMD_2022_10K page 47", "calculate", "get_financial_facts(AAPL, Revenues)"
    text: str


@dataclass(frozen=True)
class FigureSource:
    figure: str  # as written in the answer, e.g. "$23,601 million"
    source: SourceKind
    detail: str | None  # the evidence's label; None if unverified


def figure_sources(answer: str, evidence: list[Evidence]) -> list[FigureSource]:
    """The source of each figure in the answer, in answer order (each figure text once)."""
    order = {kind: i for i, kind in enumerate(SOURCE_ORDER)}
    ranked = sorted(evidence, key=lambda e: order.get(e.kind, len(order)))
    indexed = [(e, Source.from_text(e.text)) for e in ranked]
    out: list[FigureSource] = []
    seen: set[str] = set()
    labels = [m.span() for m in NOT_FIGURES.finditer(answer)]
    for n in answer_figures(answer):
        if any(start <= n.start < end for start, end in labels):
            continue
        if n.text in seen:
            continue
        seen.add(n.text)
        match = next((e for e, src in indexed if src.contains(n)), None)
        if match is None:
            out.append(FigureSource(n.text, "unverified", None))
        else:
            out.append(FigureSource(n.text, match.kind, match.label))
    return out
