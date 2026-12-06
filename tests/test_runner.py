"""Tests for the runner's pure aggregation functions, with fake records (no LLM or DB)."""

import pytest
from langchain_core.documents import Document

from stockdesk import rag
from stockdesk.evals import runner
from stockdesk.evals.dataset import EvalCase
from stockdesk.evals.judge import Verdict
from stockdesk.evals.runner import QuestionRecord, aggregate, percentile, summarize_run


def record(**overrides) -> QuestionRecord:
    fields = dict(
        id="q",
        doc_name="DOC",
        question="?",
        gold_answer="1",
        answer="1",
        retrieved_pages=[1, 2, 2],
        correct=True,
        judge_reason="ok",
        page_hit=True,
        evidence_hit=True,
        refusal=False,
        distinct_pages=2,
        context_chars=1000,
        latency_ms=100.0,
        error=None,
    )
    fields.update(overrides)
    return QuestionRecord(**fields)


def error_record() -> QuestionRecord:
    return record(
        answer=None,
        retrieved_pages=[],
        correct=False,
        judge_reason=None,
        page_hit=False,
        evidence_hit=False,
        distinct_pages=0,
        context_chars=0,
        latency_ms=None,
        error="answer: RagError: boom",
    )


# percentile


def test_percentile_interpolates():
    assert percentile([10, 20, 30, 40], 50) == 25
    assert percentile([10, 20, 30, 40], 95) == pytest.approx(38.5)


def test_percentile_single_and_empty():
    assert percentile([7.0], 95) == 7.0
    assert percentile([], 50) is None


# summarize_run


def test_summarize_run_rates_and_latency():
    records = [
        record(latency_ms=100.0, context_chars=2000),
        record(correct=False, page_hit=False, latency_ms=200.0, distinct_pages=4),
        record(correct=False, evidence_hit=False, refusal=True, latency_ms=300.0, distinct_pages=3),
        record(latency_ms=400.0, distinct_pages=3),
    ]
    s = summarize_run(records)

    assert s["n"] == 4
    assert s["accuracy"] == 0.5
    assert s["page_hit_rate"] == 0.75
    assert s["evidence_hit_rate"] == 0.75
    assert s["refusal_rate"] == 0.25
    assert s["avg_distinct_pages"] == 3.0
    assert s["avg_context_chars"] == 1250
    assert s["latency_p50_ms"] == 250.0
    assert s["latency_p95_ms"] == pytest.approx(385.0)
    assert s["error_count"] == 0


def test_summarize_run_errors_count_as_wrong_but_skip_latency_and_pages():
    s = summarize_run([record(latency_ms=100.0, distinct_pages=4), error_record()])

    assert s["accuracy"] == 0.5
    assert s["page_hit_rate"] == 0.5
    assert s["error_count"] == 1
    assert s["avg_distinct_pages"] == 4.0
    assert s["avg_context_chars"] == 1000
    assert s["latency_p50_ms"] == 100.0


def test_summarize_run_all_errors():
    s = summarize_run([error_record(), error_record()])

    assert s["accuracy"] == 0.0
    assert s["error_count"] == 2
    assert s["avg_distinct_pages"] is None
    assert s["avg_context_chars"] is None
    assert s["latency_p50_ms"] is None


# aggregate


def test_aggregate_mean_and_sample_std():
    summaries = [
        {"accuracy": 0.4, "error_count": 0},
        {"accuracy": 0.5, "error_count": 1},
        {"accuracy": 0.6, "error_count": 2},
    ]
    agg = aggregate(summaries)

    assert agg["accuracy"]["mean"] == pytest.approx(0.5)
    assert agg["accuracy"]["std"] == pytest.approx(0.1)
    assert agg["error_count"] == {"mean": 1, "std": 1.0}


def test_aggregate_single_run_has_zero_std():
    agg = aggregate([summarize_run([record()])])

    assert agg["accuracy"] == {"mean": 1.0, "std": 0.0}


def test_aggregate_skips_none_values():
    agg = aggregate([{"latency_p50_ms": None}, {"latency_p50_ms": 120.0}])

    assert agg["latency_p50_ms"] == {"mean": 120.0, "std": 0.0}
    assert agg["accuracy"] == {"mean": None, "std": None}


def test_summarize_run_averages_answer_chars_over_answered_questions():
    records = [record(answer_chars=100), record(answer_chars=300), error_record()]

    assert summarize_run(records)["avg_answer_chars"] == 200


def test_summarize_run_answer_chars_missing_in_old_records():
    assert summarize_run([record()])["avg_answer_chars"] is None


def timing(**overrides) -> dict:
    t = dict(
        model_calls=2,
        model_ms=2000.0,
        model_call_ms=[800.0, 1200.0],
        searches=2,
        search_ms=500.0,
        embed_ms=300.0,
        db_ms=100.0,
        pages_ms=60.0,
        calculate_calls=1,
        calculate_ms=0.5,
    )
    t.update(overrides)
    return t


def test_summarize_run_averages_agent_timing():
    records = [
        record(timing=timing(), input_tokens=1000, output_tokens=100, cache_read_tokens=0),
        record(
            timing=timing(model_calls=4, model_ms=6000.0, searches=1, embed_ms=200.0),
            input_tokens=3000,
            output_tokens=300,
            cache_read_tokens=2048,
        ),
        error_record(),
    ]
    s = summarize_run(records)

    assert s["avg_model_calls"] == 3
    assert s["avg_model_ms"] == 4000
    assert s["avg_model_ms_per_call"] == pytest.approx(8000 / 6)
    assert s["avg_searches"] == 1.5
    assert s["avg_search_embed_ms"] == pytest.approx(500 / 3)  # per search, not per question
    assert s["avg_search_db_ms"] == pytest.approx(200 / 3)
    assert s["avg_search_pages_ms"] == pytest.approx(120 / 3)
    assert s["avg_calculate_ms"] == 0.5
    assert (s["avg_input_tokens"], s["avg_output_tokens"]) == (2000, 200)
    assert s["avg_cache_read_tokens"] == 1024


def test_summarize_run_timing_is_none_without_agent_records():
    s = summarize_run([record()])

    assert s["avg_model_calls"] is None
    assert s["avg_search_embed_ms"] is None
    assert s["avg_cache_read_tokens"] is None


def test_summarize_run_calculate_ms_is_none_without_calculate_calls():
    s = summarize_run([record(timing=timing(calculate_calls=0, calculate_ms=0.0))])

    assert s["avg_calculate_ms"] is None
    assert s["avg_model_calls"] == 2


# --- cost -------------------------------------------------------------------------------------


def test_cost_usd_bills_cached_input_at_the_cached_price():
    from stockdesk.evals.runner import cost_usd

    # 016's averages: 14,626 in / 384 out, no cache reads -> ~$0.0127 (README)
    assert cost_usd("gpt-5.4-mini", 14_626, 384) == pytest.approx(0.0127, abs=5e-5)
    # 019's averages with measured cache reads -> ~$0.0069 (README)
    assert cost_usd("gpt-5.4-mini", 9_408, 252, 1_880) == pytest.approx(0.0069, abs=5e-5)
    assert cost_usd("gpt-5.4-mini", 1_000_000, 0, 1_000_000) == pytest.approx(0.075)


def test_cost_usd_is_none_for_unpriced_models_or_missing_tokens():
    from stockdesk.evals.runner import cost_usd

    assert cost_usd("some-other-model", 100, 10) is None
    assert cost_usd(None, 100, 10) is None
    assert cost_usd("gpt-5.4-mini", None, 10) is None


def test_summarize_run_averages_cost():
    records = [record(cost_usd=0.01), record(cost_usd=0.03), record(cost_usd=None)]
    assert summarize_run(records)["avg_cost_usd"] == pytest.approx(0.02)


# --- concurrency and retries --------------------------------------------------------------------

import threading  # noqa: E402
import time  # noqa: E402

import httpx  # noqa: E402
import openai  # noqa: E402


def cases(n: int) -> list[EvalCase]:
    return [EvalCase(f"id_{i:02d}", "DOC", f"q{i}", "g", [1], ["e"]) for i in range(n)]


def test_run_cases_keeps_case_order_and_bounds_concurrency(monkeypatch):
    lock, active, peak = threading.Lock(), [0], [0]

    def fake_evaluate(case: EvalCase, open_setting: bool = False) -> QuestionRecord:
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        time.sleep(0.02 * (int(case.id[-2:]) % 3))  # finish out of order
        with lock:
            active[0] -= 1
        return record(id=case.id)

    monkeypatch.setattr(runner, "evaluate_case", fake_evaluate)
    done = []
    records = runner.run_cases(cases(12), concurrency=4, on_done=lambda i, c, r: done.append(i))
    assert [r.id for r in records] == [c.id for c in cases(12)]
    assert 1 < peak[0] <= 4
    assert sorted(done) == list(range(1, 13))


def test_run_cases_sequential_matches_concurrent(monkeypatch):
    monkeypatch.setattr(
        runner, "evaluate_case", lambda case, open_setting=False: record(id=case.id)
    )
    assert runner.run_cases(cases(5), 1) == runner.run_cases(cases(5), 3)


def rate_limit(retry_after: str | None = None) -> openai.RateLimitError:
    headers = {"retry-after": retry_after} if retry_after else {}
    request = httpx.Request("POST", "https://api.openai.test/v1/chat/completions")
    response = httpx.Response(429, headers=headers, request=request)
    return openai.RateLimitError("rate limited", response=response, body=None)


def test_call_with_retry_retries_rate_limits_then_succeeds():
    calls, sleeps = [], []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise rate_limit()
        return "ok"

    assert runner.call_with_retry(flaky, attempts=5, sleep=sleeps.append) == "ok"
    assert len(calls) == 3 and len(sleeps) == 2 and sleeps[1] > 0


def test_call_with_retry_gives_up_and_does_not_retry_other_errors():
    sleeps = []
    with pytest.raises(openai.RateLimitError):
        runner.call_with_retry(lambda: (_ for _ in ()).throw(rate_limit()), 3, sleeps.append)
    assert len(sleeps) == 2
    calls = []

    def bad():
        calls.append(1)
        raise ValueError("not retryable")

    with pytest.raises(ValueError):
        runner.call_with_retry(bad, 5, sleeps.append)
    assert len(calls) == 1


def test_retry_delay_is_exponential_honors_retry_after_and_is_capped():
    mid = lambda: 0.5  # noqa: E731 - jitter factor 1.0
    assert runner.retry_delay(rate_limit(), 0, mid) == runner.RETRY_BASE_S
    assert runner.retry_delay(rate_limit(), 2, mid) == runner.RETRY_BASE_S * 4
    assert runner.retry_delay(rate_limit("30"), 0, mid) == 30.0
    assert runner.retry_delay(rate_limit(), 20, mid) == runner.RETRY_MAX_S


def test_rag_records_the_question_as_its_only_query(monkeypatch):
    doc = Document(page_content="Revenue was 42.", metadata={"doc_name": "DOC", "page": 3})
    result = rag.RagResult(answer="Answer: 42 (page 3)", docs=[doc])
    settings = runner.get_settings().model_copy(update={"answer_mode": "rag"})
    monkeypatch.setattr(runner, "get_settings", lambda: settings)
    monkeypatch.setattr(runner.rag, "answer", lambda q, d: result)
    monkeypatch.setattr(runner, "judge", lambda q, g, a: Verdict(correct=True, reason="ok"))
    case = EvalCase("q1", "DOC", "Revenue?", "42", [3], ["Revenue was 42."])

    record = runner.evaluate_case(case)

    assert record.error is None
    assert record.queries == ["Revenue?"]
    assert record.retrieved_pages == [3]


# --- open setting (--open) ----------------------------------------------------------------------


@pytest.fixture
def open_setting(monkeypatch):
    """Fakes for routing, RAG, agent and judge; returns the calls they saw."""
    from stockdesk import routing
    from stockdesk.routing import FilingQuery, Resolution, parse_doc_name

    calls: dict[str, list] = {"rag": [], "agent": []}
    q = FilingQuery(company="X", fiscal_year=2022, quarter=None, report_type=None)
    outcomes = {
        "right": Resolution(
            "resolved", q, filing=parse_doc_name("AMD_2022_10K"), input_tokens=100, output_tokens=10
        ),
        "wrong": Resolution("resolved", q, filing=parse_doc_name("AMD_2015_10K")),
        "ambiguous": Resolution(
            "ambiguous",
            q,
            candidates=[parse_doc_name("AMD_2015_10K"), parse_doc_name("AMD_2022_10K")],
        ),
    }
    monkeypatch.setattr(routing, "resolve", lambda question: outcomes[question])

    def docs(doc_name):
        return [
            Document(page_content="Revenue was 42.", metadata={"doc_name": doc_name, "page": 3})
        ]

    def fake_rag(question, doc_name):
        calls["rag"].append(doc_name)
        return rag.RagResult(
            answer="Answer: 42",
            docs=docs(doc_name),
            input_tokens=1000,
            output_tokens=50,
            cache_read_tokens=0,
        )

    def fake_agent(question, doc_name, routed=None):
        calls["agent"].append((doc_name, routed.doc_name if routed else None))
        return rag.RagResult(
            answer="Answer: 42",
            docs=docs(routed.doc_name),
            input_tokens=1000,
            output_tokens=50,
            cache_read_tokens=0,
        )

    monkeypatch.setattr(runner.rag, "answer", fake_rag)
    monkeypatch.setattr(runner.agent, "answer", fake_agent)
    monkeypatch.setattr(runner, "judge", lambda q, g, a: Verdict(correct=True, reason="ok"))

    def use(mode: str) -> None:
        settings = runner.get_settings().model_copy(
            update={"answer_mode": mode, "llm_model": "gpt-5.4-mini"}
        )
        monkeypatch.setattr(runner, "get_settings", lambda: settings)

    use("rag")
    calls["use"] = use  # type: ignore[assignment]
    return calls


def open_case(question: str) -> EvalCase:
    return EvalCase("q1", "AMD_2022_10K", question, "42", [3], ["Revenue was 42."])


def test_open_setting_answers_from_the_routed_filing(open_setting):
    record = runner.evaluate_case(open_case("right"), open_setting=True)

    assert open_setting["rag"] == ["AMD_2022_10K"]
    assert record.error is None and record.correct and record.page_hit
    assert record.routing is not None
    assert record.routing["doc_name"] == "AMD_2022_10K" and record.routing["correct"]
    assert record.routing["extracted"]["company"] == "X"
    # the routing call's tokens are part of the question's
    assert (record.input_tokens, record.output_tokens) == (1100, 60)
    assert record.cost_usd == pytest.approx((1100 * 0.75 + 60 * 4.5) / 1e6)


def test_open_setting_page_hit_needs_the_gold_filing(open_setting):
    record = runner.evaluate_case(open_case("wrong"), open_setting=True)
    assert open_setting["rag"] == ["AMD_2015_10K"]
    assert record.routing is not None and not record.routing["correct"]
    assert record.retrieved_pages == [3] and not record.page_hit  # page 3 of another filing
    assert record.evidence_hit  # the text matched, whichever filing it came from


def test_open_setting_unroutable_question_is_an_error(open_setting):
    record = runner.evaluate_case(open_case("ambiguous"), open_setting=True)
    assert open_setting["rag"] == []
    assert record.error is not None and record.error.startswith("routing: ambiguous")
    assert not record.correct
    assert record.routing is not None
    assert record.routing["candidates"] == ["AMD_2015_10K", "AMD_2022_10K"]
    summary = runner.summarize_run([record])
    assert summary["routing_accuracy"] == 0.0 and summary["error_count"] == 1


def test_open_setting_agent_gets_the_routed_filing_as_default(open_setting):
    open_setting["use"]("agent")
    runner.evaluate_case(open_case("right"), open_setting=True)
    assert open_setting["agent"] == [(None, "AMD_2022_10K")]


def test_given_setting_has_no_routing(open_setting):
    record = runner.evaluate_case(open_case("never routed"))
    assert open_setting["rag"] == ["AMD_2022_10K"] and record.routing is None
    assert runner.summarize_run([record])["routing_accuracy"] is None
