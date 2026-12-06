"""Run a hand-written question set through the /ask path and record answers with their sources.

    uv run python -m stockdesk.evals.smoke --file smoke/edgar_smoke.jsonl --name smoke_edgar
        [--mode agent]

For live filings and market data, which FinanceBench does not cover: there is no gold answer
and no judge. Each line of the file is {id, question, expected_answer, filing?}; expected
answers are written and checked by hand. Every question is asked without a doc_name (the open
setting, as /ask does), and the record keeps what a person needs to check the answer: the filing
it was routed to, the answer, its citations, where each figure came from, and the tool calls.
Writes results/<name>.json.
"""

import argparse
import faulthandler
import json
import sys
import time
from functools import partial
from pathlib import Path
from typing import Any

from stockdesk.api.app import ApiError, answer_question, build_llm
from stockdesk.config import get_settings
from stockdesk.cost import cost_usd
from stockdesk.deadline import DeadlineExceeded, call_with_deadline
from stockdesk.evals.runner import RESULTS_DIR, display_path, git_state
from stockdesk.observability import configure_cli_logging

STALL_DUMP_S = 300


def ask(question: str, mode: str, llm: Any) -> dict[str, Any]:
    """One question through /ask's answering path; errors are recorded, not raised."""
    start = time.perf_counter()
    try:
        fields = answer_question(question, None, mode, llm)
    except ApiError as e:
        return {"error": f"{e.status} {e.code}: {e.message}", "details": e.details}
    out: dict[str, Any] = json.loads(json.dumps(fields, default=lambda o: o.model_dump()))
    out["latency_ms"] = (time.perf_counter() - start) * 1000
    out["cost_usd"] = cost_usd(
        get_settings().llm_model,
        out["input_tokens"],
        out["output_tokens"],
        out["cached_input_tokens"],
    )
    return out


def summary_lines(record: dict[str, Any]) -> list[str]:
    """A readable block per question: routing, final answer, sources."""
    r = record["result"]
    lines = [f"{record['id']}: {record['question']}"]
    if "error" in r:
        return [*lines, f"  ERROR {r['error']}"]
    routed = r["doc_name"]
    expected = record.get("filing")
    mark = (
        ""
        if not expected
        else (" (expected filing)" if routed == expected else f" (expected {expected})")
    )
    lines.append(f"  filing: {routed}{mark}")
    lines.append(f"  answer: {r['final_answer'] or r['answer'][-200:]}")
    for s in r["figure_sources"]:
        lines.append(f"    {s['figure']:<22} {s['source']:<12} {s['detail'] or ''}")
    cites = ", ".join(c["label"] for c in r["citations"])
    if cites:
        lines.append(f"  cites: {cites}")
    tools = ", ".join(t["name"] for t in r["tool_calls"])
    if tools:
        lines.append(f"  tools: {tools}")
    lines.append(f"  {r['latency_ms'] / 1000:.1f} s, ${r['cost_usd'] or 0:.4f}")
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a hand-written smoke or demo question set.")
    parser.add_argument("--file", required=True, type=Path)
    parser.add_argument("--name", required=True, help="results/<name>.json")
    parser.add_argument("--mode", choices=["rag", "agent"], default="agent")
    parser.add_argument("--force", action="store_true", help="overwrite an existing results file")
    args = parser.parse_args(argv)
    configure_cli_logging(get_settings().log_level)
    out_path = RESULTS_DIR / f"{args.name}.json"
    if out_path.exists() and not args.force:
        print(f"error: {display_path(out_path)} exists. Use --force.", file=sys.stderr)
        return 1
    llm = build_llm()
    if llm is None:
        print("error: LLM_MODEL is not set", file=sys.stderr)
        return 1
    questions = [json.loads(line) for line in args.file.read_text().splitlines() if line.strip()]
    records = []
    for q in questions:
        print(f"asking {q['id']} ...", flush=True)
        # a question that takes longer than this dumps every thread's stack to stderr (and
        # again every STALL_DUMP_S), so a stall shows where it waits
        faulthandler.dump_traceback_later(STALL_DUMP_S, repeat=True)
        try:
            try:
                result = call_with_deadline(
                    partial(ask, q["question"], args.mode, llm),
                    get_settings().cli_call_deadline_s,
                    q["id"],
                )
            except DeadlineExceeded as e:
                result = {"error": str(e)}
        finally:
            faulthandler.cancel_dump_traceback_later()
        record = {**q, "result": result}
        records.append(record)
        print("\n".join(summary_lines(record)) + "\n", flush=True)
    results = {
        "name": args.name,
        "file": display_path(args.file.resolve()),
        "mode": args.mode,
        "model": get_settings().llm_model,
        "git": git_state(),
        "records": records,
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {display_path(out_path)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
