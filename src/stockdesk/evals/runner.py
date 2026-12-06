"""Run the FinanceBench eval and save the results to results/<name>.json.

Usage:
    uv run python -m stockdesk.evals.runner --name 001_naive_1000 [--runs 3] [--split dev]
        [--concurrency 4] [--open] [--force]

--open withholds each question's doc_name (the open setting): the question is routed first
(stockdesk.routing), then answered from the filing it was routed to; the agent gets that filing
as its default and may search others. A question routed to no single filing (ambiguous or
unresolved) is recorded with a "routing: ..." error, so it counts as wrong. Page hit then counts
only pages of the gold filing; latency and tokens include the routing call.

ANSWER_MODE=agent answers with the LangGraph agent instead of the RAG pipeline; its records also
hold the tool calls and steps. Page and evidence hit then use every page the agent's searches
returned.

Within a run, up to --concurrency questions (default EVAL_CONCURRENCY, 4) are answered and
judged at once, each in a worker thread; runs follow one another, and records are kept in
question-id order, so a results file has the same shape and order as a sequential run
(--concurrency 1). Rate-limit and 5xx errors from the API are retried with exponential backoff
(honoring Retry-After). A question that still fails is recorded with its error and the run
continues. Per-question latency is measured per question, so it can rise under concurrency if
the API or the database is the bottleneck.
"""

import argparse
import asyncio
import json
import logging
import math
import random
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import openai

from stockdesk import agent, rag, routing
from stockdesk.answer_format import is_refusal
from stockdesk.answering import build_context
from stockdesk.config import get_settings
from stockdesk.cost import cost_usd
from stockdesk.data import ROOT, SPLITS, dataset_info
from stockdesk.deadline import call_with_deadline
from stockdesk.evals.dataset import EvalCase, load_cases
from stockdesk.evals.groundedness import GROUNDEDNESS_METRICS, check_record
from stockdesk.evals.groundedness import summarize as summarize_groundedness
from stockdesk.evals.judge import JUDGE_VERSION, judge
from stockdesk.evals.metrics import METRICS_VERSION, distinct_pages, evidence_hit, page_hit
from stockdesk.evals.stats import question_cis
from stockdesk.observability import configure_cli_logging, configure_tracing, shutdown_tracing
from stockdesk.store import get_store

log = logging.getLogger("stockdesk.evals.runner")
# retried with backoff: the API is busy, not the request wrong
RETRYABLE = (openai.RateLimitError, openai.InternalServerError)
RETRY_ATTEMPTS = 6
RETRY_BASE_S = 2.0
RETRY_MAX_S = 60.0

RESULTS_DIR = ROOT / "results"
SUMMARY_METRICS = [
    "accuracy",
    "page_hit_rate",
    "evidence_hit_rate",
    "refusal_rate",
    "avg_distinct_pages",
    "avg_context_chars",
    "avg_answer_chars",
    "latency_p50_ms",
    "latency_p95_ms",
    "error_count",
    # tokens: both modes from 016 on (cache reads from 017); None for older results
    "avg_input_tokens",
    "avg_output_tokens",
    "avg_cache_read_tokens",
    "avg_cost_usd",  # answering model only (no judge or embeddings); None if unpriced
    "routing_accuracy",  # --open: routed to the gold filing; None in the given setting
]
# ANSWER_MODE=agent timing breakdown (from 017): per question unless the comment says otherwise
TIMING_METRICS = [
    "avg_model_calls",
    "avg_model_ms",
    "avg_model_ms_per_call",
    "avg_searches",
    "avg_search_embed_ms",  # per search
    "avg_search_db_ms",  # per search
    "avg_search_pages_ms",  # per search
    "avg_calculate_ms",  # per calculate call
]
SUMMARY_METRICS += TIMING_METRICS
# numbers, citations and calculate claims traced to retrieved pages and tool calls
# (evals.groundedness); None in files written before it (see its command for those)
SUMMARY_METRICS += GROUNDEDNESS_METRICS


@dataclass
class QuestionRecord:
    id: str
    doc_name: str
    question: str
    gold_answer: str
    answer: str | None
    retrieved_pages: list[int]  # in retrieval order
    correct: bool
    judge_reason: str | None
    page_hit: bool
    evidence_hit: bool
    refusal: bool
    distinct_pages: int
    context_chars: int | None  # characters of context sent to the LLM; None in pre-005 files
    latency_ms: float | None  # latency of rag.answer() / agent.answer() only
    error: str | None
    queries: list[str] | None = None  # searched; None pre-008
    answer_chars: int | None = None  # length of the answer; None pre-012
    input_tokens: int | None = None  # summed over the question's LLM calls; None pre-016
    output_tokens: int | None = None
    cache_read_tokens: int | None = None  # part of input_tokens served from cache; None pre-017
    # ANSWER_MODE=agent only: [{name, args, pages, result}] in order, and tool calls run
    tool_calls: list[dict[str, Any]] | None = None
    steps: int | None = None
    llm_usage: list[dict[str, Any]] | None = None  # agent: tokens per LLM call; None pre-017
    timing: dict[str, Any] | None = None  # agent: graph.timing_summary() breakdown; None pre-017
    groundedness: dict[str, Any] | None = (
        None  # evals.groundedness.check_record(); None in older files
    )
    cost_usd: float | None = None  # answering model's tokens at PRICES_PER_1M; None if unknown
    # --open: {status, doc_name, correct, candidates, extracted, ms, input/output/cache tokens}
    routing: dict[str, Any] | None = None


# --- aggregation (pure) -----------------------------------------------------------------------


def percentile(values: list[float], q: float) -> float | None:
    """The q-th percentile (0-100) with linear interpolation between ranks; None if empty."""
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def mean_or_none(values: list[float | int | None]) -> float | None:
    """Mean of the non-None values, or None if there are none."""
    present = [v for v in values if v is not None]
    return statistics.mean(present) if present else None


def summarize_run(records: list[QuestionRecord]) -> dict[str, float | int | None]:
    """Summary metrics for one run.

    Rates (accuracy, hit rates, refusal rate) are over ALL questions, so an errored question
    counts as incorrect and as a miss. Averages (distinct pages, context and answer chars) and
    latency percentiles are over questions that got an answer, since errored ones have no
    retrieval or latency.
    """
    n = len(records)
    ok = [r for r in records if r.error is None]

    def rate(flag: str) -> float | None:
        return sum(getattr(r, flag) for r in records) / n if n else None

    latencies = [r.latency_ms for r in ok if r.latency_ms is not None]
    routed = [r.routing for r in records if r.routing is not None]
    return {
        **summarize_tokens_and_timing(ok),
        **summarize_groundedness([vars(r) for r in records]),
        "n": n,
        "accuracy": rate("correct"),
        "page_hit_rate": rate("page_hit"),
        "evidence_hit_rate": rate("evidence_hit"),
        "refusal_rate": rate("refusal"),
        "avg_distinct_pages": statistics.mean(r.distinct_pages for r in ok) if ok else None,
        "avg_context_chars": mean_or_none([r.context_chars for r in ok]),
        "avg_answer_chars": mean_or_none([r.answer_chars for r in ok]),
        "latency_p50_ms": percentile(latencies, 50),
        "latency_p95_ms": percentile(latencies, 95),
        "error_count": n - len(ok),
        "routing_accuracy": (sum(r["correct"] for r in routed) / len(routed) if routed else None),
    }


def ratio_or_none(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def summarize_tokens_and_timing(ok: list[QuestionRecord]) -> dict[str, float | int | None]:
    """Token and agent-timing averages over answered questions that recorded them."""
    timed = [r.timing for r in ok if r.timing is not None]

    def total(key: str) -> float:
        return float(sum(t[key] for t in timed))

    result: dict[str, float | int | None] = {
        "avg_input_tokens": mean_or_none([r.input_tokens for r in ok]),
        "avg_output_tokens": mean_or_none([r.output_tokens for r in ok]),
        "avg_cache_read_tokens": mean_or_none([r.cache_read_tokens for r in ok]),
        "avg_cost_usd": mean_or_none([r.cost_usd for r in ok]),
    }
    if not timed:
        return result | dict.fromkeys(TIMING_METRICS)
    return result | {
        "avg_model_calls": total("model_calls") / len(timed),
        "avg_model_ms": total("model_ms") / len(timed),
        "avg_model_ms_per_call": ratio_or_none(total("model_ms"), total("model_calls")),
        "avg_searches": total("searches") / len(timed),
        "avg_search_embed_ms": ratio_or_none(total("embed_ms"), total("searches")),
        "avg_search_db_ms": ratio_or_none(total("db_ms"), total("searches")),
        "avg_search_pages_ms": ratio_or_none(total("pages_ms"), total("searches")),
        "avg_calculate_ms": ratio_or_none(total("calculate_ms"), total("calculate_calls")),
    }


def aggregate(summaries: list[dict[str, Any]]) -> dict[str, dict[str, float | None]]:
    """Mean and sample standard deviation of each summary metric across runs.

    std is 0.0 for a single run. Runs where a metric is None are left out of that metric.
    """
    result = {}
    for metric in SUMMARY_METRICS:
        values = [s[metric] for s in summaries if s.get(metric) is not None]
        result[metric] = {
            "mean": statistics.mean(values) if values else None,
            "std": statistics.stdev(values) if len(values) > 1 else (0.0 if values else None),
        }
    return result


# --- running ----------------------------------------------------------------------------------


def retrieved_text(docs: list[Any]) -> dict[int, str]:
    """The text the model saw, per page (a page's chunks joined), for the groundedness check."""
    pages: dict[int, str] = {}
    for d in docs:
        pages[d.metadata["page"]] = pages.get(d.metadata["page"], "") + "\n" + d.page_content
    return pages


def retry_delay(error: Exception, attempt: int, rng: Callable[[], float] = random.random) -> float:
    """Seconds to wait before retry number attempt+1: exponential with jitter, at least the
    server's Retry-After, capped at RETRY_MAX_S."""
    delay = RETRY_BASE_S * 2**attempt * (0.5 + rng())
    response = getattr(error, "response", None)
    retry_after = response.headers.get("retry-after") if response is not None else None
    try:
        delay = max(delay, float(retry_after)) if retry_after else delay
    except ValueError:
        pass
    return float(min(delay, RETRY_MAX_S))


def call_with_retry[T](
    fn: Callable[[], T],
    attempts: int = RETRY_ATTEMPTS,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """fn(), retried on RETRYABLE errors; the last error is raised."""
    for attempt in range(attempts):
        try:
            return fn()
        except RETRYABLE as e:
            if attempt == attempts - 1:
                raise
            delay = retry_delay(e, attempt)
            log.warning(
                "%s; retry %d/%d in %.1f s", type(e).__name__, attempt + 1, attempts - 1, delay
            )
            sleep(delay)
    raise AssertionError("unreachable")


def route_case(case: EvalCase) -> tuple[routing.Resolution, dict[str, Any]]:
    """The open setting's first step: route the question without its doc_name."""
    start = time.perf_counter()
    r = call_with_retry(lambda: routing.resolve(case.question))
    doc = r.filing.doc_name if r.filing else None
    return r, {
        "status": r.status,
        "doc_name": doc,
        "correct": doc == case.doc_name,
        "candidates": [c.doc_name for c in r.candidates],
        "extracted": r.query.model_dump() if r.query else None,
        "ms": (time.perf_counter() - start) * 1000,
        "input_tokens": r.input_tokens,
        "output_tokens": r.output_tokens,
        "cache_read_tokens": r.cache_read_tokens,
    }


def evaluate_case(case: EvalCase, open_setting: bool = False) -> QuestionRecord:
    """Answer, score and judge one case; with open_setting, route it first. Never raises:
    errors are recorded on the record."""
    record = QuestionRecord(
        id=case.id,
        doc_name=case.doc_name,
        question=case.question,
        gold_answer=case.gold_answer,
        answer=None,
        retrieved_pages=[],
        correct=False,
        judge_reason=None,
        page_hit=False,
        evidence_hit=False,
        refusal=False,
        distinct_pages=0,
        context_chars=0,
        latency_ms=None,
        error=None,
    )
    use_agent = get_settings().answer_mode == "agent"
    resolution: routing.Resolution | None = None
    if open_setting:
        try:
            resolution, record.routing = route_case(case)
        except Exception as e:  # noqa: BLE001
            record.error = f"routing: {type(e).__name__}: {e}"
            return record
        if resolution.filing is None:
            record.error = f"routing: {resolution.status}: {resolution.message}"
            return record

    def run_answer() -> rag.RagResult | agent.AgentResult:
        if resolution is None:
            return (agent.answer if use_agent else rag.answer)(case.question, case.doc_name)
        assert resolution.filing is not None
        if use_agent:  # the routed filing is a default; the agent may search others
            return agent.answer(case.question, None, routed=resolution.filing)
        return rag.answer(case.question, resolution.filing.doc_name)

    def timed_answer() -> tuple[rag.RagResult | agent.AgentResult, float]:
        start = time.perf_counter()  # latency of the attempt that succeeded
        out = run_answer()
        return out, (time.perf_counter() - start) * 1000

    try:
        deadline = get_settings().cli_call_deadline_s
        result, record.latency_ms = call_with_retry(
            lambda: call_with_deadline(timed_answer, deadline, "answer")
        )
    except Exception as e:  # noqa: BLE001 - one bad question must not stop the run
        record.error = f"answer: {type(e).__name__}: {e}"
        return record

    pages = [d.metadata["page"] for d in result.docs]
    gold_doc_pages = [
        d.metadata["page"] for d in result.docs if d.metadata.get("doc_name") == case.doc_name
    ]
    record.answer = result.answer
    record.answer_chars = len(result.answer)
    record.retrieved_pages = pages
    record.page_hit = page_hit(gold_doc_pages, case.evidence_pages)  # same page, other filing: miss
    record.evidence_hit = evidence_hit([d.page_content for d in result.docs], case.evidence_texts)
    record.refusal = is_refusal(result.answer)
    record.distinct_pages = distinct_pages(pages)
    record.input_tokens = result.input_tokens
    record.output_tokens = result.output_tokens
    record.cache_read_tokens = result.cache_read_tokens
    if record.routing is not None:  # end to end: the routing call is part of the answer
        assert record.latency_ms is not None
        record.latency_ms += record.routing["ms"]
        for key in ("input_tokens", "output_tokens", "cache_read_tokens"):
            setattr(record, key, (getattr(record, key) or 0) + record.routing[key])
    record.cost_usd = cost_usd(
        get_settings().llm_model,
        record.input_tokens,
        record.output_tokens,
        record.cache_read_tokens,
    )
    if isinstance(result, agent.AgentResult):
        record.queries = result.queries
        record.tool_calls = [asdict(call) for call in result.tool_calls]
        record.steps = result.steps
        record.llm_usage = result.llm_usage
        record.timing = result.timing
        record.context_chars = result.context_chars  # all tool replies the model read
    else:
        record.queries = [case.question]
        record.context_chars = len(build_context(result.docs))
    record.groundedness = check_record(asdict(record), retrieved_text(result.docs))

    try:
        verdict = call_with_retry(
            lambda: call_with_deadline(
                lambda: judge(case.question, case.gold_answer, result.answer),
                get_settings().cli_call_deadline_s,
                "judge call",
            )
        )
        record.correct = verdict.correct
        record.judge_reason = verdict.reason
    except Exception as e:  # noqa: BLE001
        record.error = f"judge: {type(e).__name__}: {e}"
    return record


Progress = Callable[[int, EvalCase, QuestionRecord], None]


def run_cases(
    cases: list[EvalCase],
    concurrency: int = 1,
    on_done: Progress | None = None,
    open_setting: bool = False,
) -> list[QuestionRecord]:
    """evaluate_case for every case, at most `concurrency` at a time; records in case order."""
    if concurrency <= 1:
        records = []
        for i, case in enumerate(cases, 1):
            records.append(evaluate_case(case, open_setting))
            if on_done:
                on_done(i, case, records[-1])
        return records
    return asyncio.run(_run_concurrently(cases, concurrency, on_done, open_setting))


async def _run_concurrently(
    cases: list[EvalCase], concurrency: int, on_done: Progress | None, open_setting: bool
) -> list[QuestionRecord]:
    semaphore = asyncio.Semaphore(concurrency)
    done = 0

    async def one(case: EvalCase) -> QuestionRecord:
        nonlocal done
        async with semaphore:
            record = await asyncio.to_thread(evaluate_case, case, open_setting)
        done += 1
        if on_done:
            on_done(done, case, record)
        return record

    return list(await asyncio.gather(*(one(c) for c in cases)))  # gather keeps case order


def git_state() -> dict[str, str | bool | None]:
    """The current commit, and whether tracked code differs from it (results/ ignored)."""

    def git(*args: str) -> str | None:
        try:
            out = subprocess.run(
                ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
            )
        except (OSError, subprocess.CalledProcessError):
            return None
        return out.stdout.strip()

    status = git("status", "--porcelain", "--", ".", ":(exclude)results")
    return {"commit": git("rev-parse", "HEAD"), "dirty": None if status is None else bool(status)}


def display_path(path: Path) -> str:
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def format_metric(stats: dict[str, float | None], digits: int = 3) -> str:
    if stats["mean"] is None:
        return "n/a"
    return f"{stats['mean']:.{digits}f} ± {stats['std']:.{digits}f}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the FinanceBench eval.")
    parser.add_argument("--name", required=True, help="experiment name, e.g. 001_naive_1000")
    parser.add_argument("--runs", type=int, default=3, help="number of runs (default 3)")
    parser.add_argument(
        "--split", choices=SPLITS, default="dev", help="dev (tuning, default), test (held out), all"
    )
    parser.add_argument(
        "--concurrency", type=int, default=None, help="questions at once (default EVAL_CONCURRENCY)"
    )
    parser.add_argument(
        "--open", action="store_true", help="withhold doc_name: route each question first"
    )
    parser.add_argument("--force", action="store_true", help="overwrite an existing results file")
    args = parser.parse_args(argv)
    setting = "open" if args.open else "given"
    configure_cli_logging(get_settings().log_level)  # retries and warnings, with timestamps
    settings = get_settings()
    if (settings.tracing or "off").lower() != "off":  # off unless TRACING is set explicitly
        configure_tracing(
            settings.tracing,
            settings.otel_exporter_otlp_endpoint,
            settings.trace_content,
            settings.phoenix_project_name,
        )
    if args.runs < 1:
        parser.error("--runs must be >= 1")
    concurrency = args.concurrency or get_settings().eval_concurrency
    if concurrency < 1:
        parser.error("--concurrency must be >= 1")

    out_path: Path = RESULTS_DIR / f"{args.name}.json"
    if out_path.exists() and not args.force:
        print(
            f"error: {display_path(out_path)} exists. Use --force to overwrite.",
            file=sys.stderr,
        )
        return 1

    config = get_settings().experiment_config()
    print(f"config: {json.dumps(config, indent=2)}")
    started = datetime.now(UTC)
    git = git_state()
    cases = load_cases(split=args.split)
    print(
        f"split: {args.split} ({len(cases)} questions), setting: {setting}, "
        f"concurrency {concurrency}"
    )
    get_store()  # build the store once, before any worker thread needs it
    wall_start = time.perf_counter()
    runs: list[dict[str, Any]] = []
    for run_idx in range(1, args.runs + 1):

        def progress(
            i: int, case: EvalCase, record: QuestionRecord, run_idx: int = run_idx
        ) -> None:
            status = "ERROR" if record.error else ("correct" if record.correct else "wrong")
            latency = f"{record.latency_ms:.0f}ms" if record.latency_ms is not None else "-"
            print(
                f"[run {run_idx}/{args.runs}] {i:>2}/{len(cases)} {case.id}  {status:<7} {latency}"
            )

        records = run_cases(cases, concurrency, progress, open_setting=args.open)
        runs.append({"summary": summarize_run(records), "records": [asdict(r) for r in records]})

    summaries = [r["summary"] for r in runs]
    aggregate_stats = aggregate(summaries)
    results = {
        "name": args.name,
        "timestamp": started.isoformat(),
        "config": config,
        "metrics_version": METRICS_VERSION,
        "judge_version": JUDGE_VERSION,  # absent before v2: those files were judged by v1
        "git": git,
        "data": dataset_info(),  # pinned FinanceBench commit and the questions file's sha256
        "split": args.split,
        "setting": setting,  # given: doc_name passed; open: routed (absent before routing)
        "n_cases": len(cases),
        "n_runs": args.runs,
        "aggregate": aggregate_stats,
        "runs": runs,
    }
    # 95% bootstrap CI over questions (evals.stats); the aggregate's std is run-to-run only
    results["question_ci"] = question_cis(results)

    RESULTS_DIR.mkdir(exist_ok=True)
    tmp = out_path.with_suffix(".json.part")
    tmp.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out_path)

    print(
        f"\n{args.name}: {args.split}, {setting}, {len(cases)} cases x {args.runs} runs "
        "(mean ± run std)"
    )
    for metric in SUMMARY_METRICS:
        digits = 5 if metric == "avg_cost_usd" else 3
        print(f"  {metric:<20} {format_metric(aggregate_stats[metric], digits)}")
    for metric, ci in results["question_ci"].items():
        print(f"  {metric:<20} 95% CI over questions {ci['ci_low']:.3f}–{ci['ci_high']:.3f}")
    if git["dirty"]:
        print("  warning: uncommitted changes; results may not match the recorded commit")
    print(f"  wall clock           {time.perf_counter() - wall_start:.1f} s")
    print(f"wrote {display_path(out_path)}")
    shutdown_tracing()  # flushes any spans
    return 0


if __name__ == "__main__":
    sys.exit(main())
