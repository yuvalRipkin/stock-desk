"""Re-judge stored answers with another judge version, without re-running the system.

    uv run python -m stockdesk.evals.rejudge [NAME ...] [--version 2] [--concurrency 8]

For each results file (default: every eval results file in results/), every answered record of
every run is graded again with judge prompt `--version` and the verdicts are written beside the
originals, to results/judge_v<version>/<name>.json; the results file itself is never changed.
Refusals are graded incorrect by rule, as the original judge did, and errored records have no
answer; neither costs a call. Every record is judged on its own, duplicates included, so the
consistency check (identical answers, same verdict) means something.

Each file holds, per run and record: the original (v1) verdict, the new verdict and its reason,
and the token usage of the call; plus a summary with accuracy under both, per run and mean, and
the questions whose majority-of-runs verdict flipped each way.
"""

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from stockdesk.config import get_settings
from stockdesk.cost import cost_usd
from stockdesk.data import file_sha256
from stockdesk.deadline import call_with_deadline
from stockdesk.evals.judge import JUDGE_VERSION, judge_with_usage
from stockdesk.evals.runner import RESULTS_DIR, call_with_retry, display_path, git_state
from stockdesk.evals.stats import majority
from stockdesk.observability import configure_cli_logging


def eval_files() -> list[Path]:
    """Every results file with judged records (runs of records with a gold answer)."""
    found = []
    for path in sorted(RESULTS_DIR.glob("*.json")):
        try:
            results = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        runs = results.get("runs") if isinstance(results, dict) else None
        if runs and isinstance(runs[0], dict) and runs[0].get("records"):
            if "gold_answer" in runs[0]["records"][0]:
                found.append(path)
    return found


def out_path(name: str, version: int) -> Path:
    return RESULTS_DIR / f"judge_v{version}" / f"{name}.json"


def rejudge_record(record: dict[str, Any], version: int) -> dict[str, Any]:
    """The new verdict for one stored record (no call for refusals and errors)."""
    row: dict[str, Any] = {
        "id": record["id"],
        "correct_v1": record["correct"],
        "correct": False,
        "reason": None,
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_tokens": 0,
        "error": None,
    }
    if record.get("error") is not None or record.get("answer") is None:
        row["reason"] = "no answer (errored record)"
        return row
    try:
        verdict, usage = call_with_retry(
            lambda: call_with_deadline(
                lambda: judge_with_usage(
                    record["question"], record["gold_answer"], record["answer"], version
                ),
                get_settings().cli_call_deadline_s,
                "judge call",
            )
        )
    except Exception as e:  # noqa: BLE001 - one failed call must not stop the file
        row["error"] = f"{type(e).__name__}: {e}"
        return row
    row.update(correct=verdict.correct, reason=verdict.reason, **usage)
    return row


YES_NO = re.compile(
    r"^\s*(does|do|did|is|are|was|were|has|have|had|can|could|will|would|should)\b", re.I
)


def is_yes_no(question: str) -> bool:
    """A question answered yes or no (it opens with an auxiliary verb)."""
    return bool(YES_NO.match(question))


def flips(runs_v1: list[list[dict[str, Any]]], key_new: str) -> dict[str, list[str]]:
    """Questions whose majority-of-runs verdict changed, by direction."""

    def share(key: str) -> dict[str, float]:
        totals: dict[str, list[bool]] = {}
        for run in runs_v1:
            for r in run:
                totals.setdefault(r["id"], []).append(bool(r[key]))
        return {q: sum(v) / len(v) for q, v in totals.items()}

    old, new = majority(share("correct_v1")), majority(share(key_new))
    return {
        "now_correct": sorted(q for q in old if new[q] and not old[q]),
        "now_wrong": sorted(q for q in old if old[q] and not new[q]),
    }


def summarize(runs: list[list[dict[str, Any]]], model: str) -> dict[str, Any]:
    def accuracy(key: str) -> list[float]:
        return [sum(r[key] for r in run) / len(run) for run in runs]

    v1, v2 = accuracy("correct_v1"), accuracy("correct")
    rows = [r for run in runs for r in run]
    tokens_in = sum(r["input_tokens"] for r in rows)
    tokens_out = sum(r["output_tokens"] for r in rows)
    cached = sum(r["cache_read_tokens"] for r in rows)
    out_base: dict[str, Any] = {}
    if rows and any(f"correct_v{b}" in rows[0] for b in (2,)):
        base_acc = accuracy("correct_v2")
        out_base = {
            "accuracy_base": sum(base_acc) / len(base_acc),
            "records_rejudged": sum(bool(r.get("rejudged")) for r in rows),
            "records_changed_from_base": sum(r["correct"] != r["correct_v2"] for r in rows),
            "questions_flipped_from_base": flips(
                [[{**r, "correct_v1": r["correct_v2"]} for r in run] for run in runs], "correct"
            ),
        }
    return {
        **out_base,
        "accuracy_v1": sum(v1) / len(v1),
        "accuracy_v2": sum(v2) / len(v2),
        "accuracy_v1_per_run": v1,
        "accuracy_v2_per_run": v2,
        "records": len(rows),
        "records_changed": sum(r["correct"] != r["correct_v1"] for r in rows),
        "judge_errors": sum(r["error"] is not None for r in rows),
        "questions_flipped": flips(runs, "correct"),
        "input_tokens": tokens_in,
        "output_tokens": tokens_out,
        "cache_read_tokens": cached,
        "cost_usd": cost_usd(model, tokens_in, tokens_out, cached),
    }


def rejudge_file(
    path: Path, version: int, concurrency: int, base: int | None = None
) -> dict[str, Any]:
    """New verdicts for a results file. With base, only yes/no questions are re-judged; every
    other record keeps its verdict from judge_v<base>/ (marked rejudged: false)."""
    results = json.loads(path.read_text())
    records = [(i, r) for i, run in enumerate(results["runs"]) for r in run["records"]]
    base_rows: list[dict[str, Any]] | None = None
    if base is not None:
        base_file = json.loads(out_path(path.stem, base).read_text())
        base_rows = [row for run in base_file["runs"] for row in run]

    def one(k: int, item: tuple[int, dict[str, Any]]) -> dict[str, Any]:
        record = item[1]
        if base_rows is None:
            return rejudge_record(record, version)
        prior = base_rows[k]
        assert prior["id"] == record["id"], f"{path.stem}: v{base} verdicts out of order"
        if not is_yes_no(record["question"]):
            carried = {**prior, "input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0}
            return {**carried, f"correct_v{base}": prior["correct"], "rejudged": False}
        row = rejudge_record(record, version)
        return {**row, f"correct_v{base}": prior["correct"], "rejudged": True}

    with ThreadPoolExecutor(max(1, concurrency)) as pool:
        rows = list(pool.map(one, range(len(records)), records))
    runs: list[list[dict[str, Any]]] = [[] for _ in results["runs"]]
    for (i, _), row in zip(records, rows, strict=True):
        runs[i].append(row)
    model = get_settings().judge_model
    return {
        "name": results["name"],
        "source": display_path(path),
        "source_sha256": file_sha256(path),  # the answers these verdicts grade
        "split": results.get("split") or "dev",
        "judge_version": version,
        "base_version": base,  # set: only yes/no questions re-judged, the rest from this version
        "judge_model": model,
        "timestamp": datetime.now(UTC).isoformat(),
        "git": git_state(),
        "summary": summarize(runs, model),
        "runs": runs,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Re-judge stored answers with another judge.")
    parser.add_argument("names", nargs="*", help="results file names (default: all)")
    parser.add_argument("--version", type=int, default=JUDGE_VERSION)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--force", action="store_true", help="redo files already re-judged")
    parser.add_argument(
        "--base",
        type=int,
        default=None,
        help="re-judge only yes/no questions; keep this version's verdicts for the rest",
    )
    args = parser.parse_args(argv)
    configure_cli_logging(get_settings().log_level)
    paths = [RESULTS_DIR / f"{n}.json" for n in args.names] if args.names else eval_files()
    total_cost = 0.0
    for path in paths:
        target = out_path(path.stem, args.version)
        if target.exists() and not args.force:
            print(f"{path.stem}: already re-judged ({display_path(target)})")
            continue
        out = rejudge_file(path, args.version, args.concurrency, args.base)
        target.parent.mkdir(exist_ok=True)
        target.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
        s = out["summary"]
        total_cost += s["cost_usd"] or 0.0
        f = s["questions_flipped"]
        if args.base is not None:
            fb = s["questions_flipped_from_base"]
            print(
                f"{path.stem}: v{args.base} {s['accuracy_base']:.1%} -> v{args.version} "
                f"{s['accuracy_v2']:.1%}; re-judged {s['records_rejudged']}, changed "
                f"{s['records_changed_from_base']}; now correct {fb['now_correct']}, now wrong "
                f"{fb['now_wrong']}; ${s['cost_usd'] or 0:.3f}",
                flush=True,
            )
            continue
        print(
            f"{path.stem}: v1 {s['accuracy_v1']:.1%} -> v{args.version} {s['accuracy_v2']:.1%}; "
            f"records changed {s['records_changed']}/{s['records']}; questions now correct "
            f"{len(f['now_correct'])}, now wrong {len(f['now_wrong'])}; judge errors "
            f"{s['judge_errors']}; ${s['cost_usd'] or 0:.3f}",
            flush=True,
        )
    print(f"total cost ${total_cost:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
