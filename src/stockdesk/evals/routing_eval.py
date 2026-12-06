"""Routing accuracy: route each FinanceBench question without its doc_name, compare with gold.

Usage:
    uv run python -m stockdesk.evals.routing_eval --name routing_v1 [--split all] [--concurrency 8]

Each question gets one stockdesk.routing.resolve() call (one LLM call; no retrieval, answering
or judge). A question counts as routed correctly only if it resolves to its gold doc_name; an
ambiguous result counts as a miss even when the gold filing is among the candidates (recorded
as gold_in_candidates). Writes results/<name>.json and prints every miss.
"""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any

from langchain_openai import ChatOpenAI

from stockdesk import routing
from stockdesk.config import get_settings
from stockdesk.data import SPLITS, dataset_info, split_doc_names
from stockdesk.evals.dataset import EvalCase, load_cases
from stockdesk.evals.runner import RESULTS_DIR, call_with_retry, display_path, git_state
from stockdesk.observability import configure_cli_logging


@dataclass
class RoutingRecord:
    id: str
    split: str  # dev or test
    question: str
    gold: str
    status: str  # resolved, ambiguous, unresolved, or error
    routed: str | None
    candidates: list[str]
    extracted: dict[str, Any] | None  # the LLM's FilingQuery
    correct: bool
    gold_in_candidates: bool
    error: str | None = None


def route_case(
    case: EvalCase, split: str, llm: Any, filings: list[routing.FilingInfo]
) -> RoutingRecord:
    """Route one question. Never raises: an API failure is recorded as status 'error'."""
    record = RoutingRecord(
        id=case.id,
        split=split,
        question=case.question,
        gold=case.doc_name,
        status="error",
        routed=None,
        candidates=[],
        extracted=None,
        correct=False,
        gold_in_candidates=False,
    )
    try:
        r = call_with_retry(lambda: routing.resolve(case.question, llm=llm, filings=filings))
    except Exception as e:  # noqa: BLE001 - one failure must not stop the run
        record.error = f"{type(e).__name__}: {e}"
        return record
    record.status = r.status
    record.routed = r.filing.doc_name if r.filing else None
    record.candidates = [c.doc_name for c in r.candidates]
    record.extracted = r.query.model_dump() if r.query else None
    record.correct = record.routed == case.doc_name
    record.gold_in_candidates = case.doc_name in record.candidates
    return record


def summarize(records: list[RoutingRecord]) -> dict[str, Any]:
    """Accuracy and the share of each outcome; per split too."""

    def stats(rs: list[RoutingRecord]) -> dict[str, Any]:
        n = len(rs)
        count = {s: sum(r.status == s for r in rs) for s in ("ambiguous", "unresolved", "error")}
        return {
            "n": n,
            "correct": sum(r.correct for r in rs),
            "accuracy": sum(r.correct for r in rs) / n if n else None,
            "wrong_filing": sum(r.status == "resolved" and not r.correct for r in rs),
            **count,
            "ambiguous_with_gold": sum(r.gold_in_candidates for r in rs),
        }

    splits = sorted({r.split for r in records})
    return {
        "all": stats(records),
        **{s: stats([r for r in records if r.split == s]) for s in splits},
    }


def describe_miss(r: RoutingRecord) -> str:
    if r.status == "resolved":
        outcome = f"-> {r.routed}"
    elif r.status == "ambiguous":
        mark = " (gold among them)" if r.gold_in_candidates else ""
        outcome = f"ambiguous: {', '.join(r.candidates)}{mark}"
    else:
        outcome = r.status + (f": {r.error}" if r.error else "")
    q = r.extracted or {}
    got = "/".join(str(q.get(k)) for k in ("company", "fiscal_year", "quarter", "report_type"))
    return f"{r.id} [{r.split}] gold {r.gold} {outcome}  (extracted {got})"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure routing accuracy on FinanceBench.")
    parser.add_argument("--name", required=True, help="results file name, e.g. routing_v1")
    parser.add_argument("--split", choices=SPLITS, default="dev")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--force", action="store_true", help="overwrite an existing results file")
    args = parser.parse_args(argv)
    settings = get_settings()
    configure_cli_logging(settings.log_level)
    if not settings.llm_model:
        print("error: LLM_MODEL is not set", file=sys.stderr)
        return 1
    out_path = RESULTS_DIR / f"{args.name}.json"
    if out_path.exists() and not args.force:
        print(f"error: {display_path(out_path)} exists. Use --force.", file=sys.stderr)
        return 1

    cases = load_cases(split=args.split)
    dev = set(split_doc_names("dev"))
    filings = routing.catalog()  # every ingested filing: routing searches all of them
    llm = ChatOpenAI(model=settings.llm_model, temperature=0, **settings.openai_client_options())
    print(f"routing {len(cases)} questions ({args.split}) over {len(filings)} filings")
    with ThreadPoolExecutor(max(1, args.concurrency)) as pool:
        records = list(
            pool.map(
                lambda c: route_case(c, "dev" if c.doc_name in dev else "test", llm, filings),
                cases,
            )
        )

    summary = summarize(records)
    results = {
        "name": args.name,
        "timestamp": datetime.now(UTC).isoformat(),
        "llm_model": settings.llm_model,
        "git": git_state(),
        "data": dataset_info(),
        "split": args.split,
        "n_filings": len(filings),
        "summary": summary,
        "records": [asdict(r) for r in records],
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    misses = [r for r in records if not r.correct]
    print(f"\nmisses ({len(misses)}):")
    for r in misses:
        print(f"  {describe_miss(r)}")
    for split, s in summary.items():
        print(
            f"{split:<4} routing accuracy {s['correct']}/{s['n']} = {s['accuracy']:.1%}; "
            f"wrong filing {s['wrong_filing']}, ambiguous {s['ambiguous']} "
            f"(gold among candidates {s['ambiguous_with_gold']}), unresolved {s['unresolved']}, "
            f"errors {s['error']}"
        )
    print(f"wrote {display_path(out_path)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
