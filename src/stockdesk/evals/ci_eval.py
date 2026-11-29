"""The gated CI eval: a fixed 10-question dev subset, one run, against a committed baseline.

Usage:
    uv run python -m stockdesk.evals.ci_eval run        # exit 1 on a regression
    uv run python -m stockdesk.evals.ci_eval baseline   # rewrite ci/eval_baseline.json

baseline: picks the subset from a results file (default 012, the default config): questions
whose outcome was the same in every run, the lowest PER_FILING ids per filing, and records
their accuracy in that file as the baseline, with MAX_DROP.

run: answers and judges the subset once with the current config (real API calls), writes
results/ci_eval.json (records as the runner writes them), and fails if accuracy is more than
max_drop below the baseline. A config that differs from the baseline's source is reported, not
failed: a change to the default config is exactly what the gate should measure. With 10
questions one run moves in steps of 10 points, so the default max_drop (0.2) fails on a loss of
3 or more questions net, not on one flip.
"""

import argparse
import json
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from stockdesk.config import get_settings
from stockdesk.data import ROOT, dataset_info
from stockdesk.evals.dataset import load_cases
from stockdesk.evals.runner import git_state, run_cases, summarize_run
from stockdesk.observability import configure_cli_logging
from stockdesk.store import get_store

BASELINE = ROOT / "ci" / "eval_baseline.json"
OUT = ROOT / "results" / "ci_eval.json"
SOURCE = ROOT / "results" / "012_prompt_v2.json"
PER_FILING = 2
MAX_DROP = 0.2


def pick_subset(results: dict[str, Any], per_filing: int = PER_FILING) -> list[dict[str, Any]]:
    """Questions with the same outcome in every run, the lowest `per_filing` ids per filing."""
    outcomes: dict[str, dict[str, Any]] = {}
    for run in results["runs"]:
        for r in run["records"]:
            q = outcomes.setdefault(r["id"], {"doc_name": r["doc_name"], "correct": []})
            q["correct"].append(bool(r["correct"]))
    picked: dict[str, list[dict[str, Any]]] = {}
    for qid, q in sorted(outcomes.items()):
        if len(set(q["correct"])) == 1 and len(picked.get(q["doc_name"], [])) < per_filing:
            picked.setdefault(q["doc_name"], []).append(
                {"id": qid, "doc_name": q["doc_name"], "correct": q["correct"][0]}
            )
    return sorted((q for qs in picked.values() for q in qs), key=lambda q: q["id"])


def make_baseline(
    results: dict[str, Any], source: str, max_drop: float = MAX_DROP
) -> dict[str, Any]:
    subset = pick_subset(results)
    return {
        "source": source,
        "rule": f"same outcome in every run of the source, lowest {PER_FILING} ids per filing",
        "config": results["config"],
        "question_ids": [q["id"] for q in subset],
        "baseline_accuracy": sum(q["correct"] for q in subset) / len(subset),
        "max_drop": max_drop,
    }


def config_diff(baseline_config: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    """Settings that differ from the baseline's (keys the baseline records only)."""
    return {
        k: {"baseline": v, "now": config.get(k)}
        for k, v in baseline_config.items()
        if config.get(k) != v
    }


def verdict(accuracy: float, baseline: dict[str, Any]) -> tuple[bool, float]:
    """(passed, threshold): fails only when accuracy is more than max_drop below baseline."""
    threshold = baseline["baseline_accuracy"] - baseline["max_drop"]
    return accuracy >= threshold - 1e-9, threshold


def run(baseline: dict[str, Any], concurrency: int, out: Path) -> int:
    wanted = set(baseline["question_ids"])
    cases = [c for c in load_cases(split="dev") if c.id in wanted]
    missing = wanted - {c.id for c in cases}
    if missing:
        print(f"error: baseline questions not in the dev split: {sorted(missing)}", file=sys.stderr)
        return 2
    config = get_settings().experiment_config()
    get_store()
    records = run_cases(cases, concurrency)
    summary = summarize_run(records)
    accuracy = float(summary["accuracy"] or 0.0)  # None only for an empty subset
    passed, threshold = verdict(accuracy, baseline)
    costs = [r.cost_usd for r in records if r.cost_usd is not None]
    report = {
        "timestamp": datetime.now(UTC).isoformat(),
        "git": git_state(),
        "data": dataset_info(),
        "config": config,
        "config_diff": config_diff(baseline["config"], config),
        "baseline": {k: baseline[k] for k in ("source", "baseline_accuracy", "max_drop")},
        "accuracy": accuracy,
        "threshold": threshold,
        "passed": passed,
        "answer_cost_usd": sum(costs) if costs else None,  # answering model only
        "summary": summary,
        "records": [asdict(r) for r in records],
    }
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for r in records:
        print(f"  {r.id}  {'correct' if r.correct else 'wrong':<7} {r.error or ''}")
    if report["config_diff"]:
        print(f"note: config differs from the baseline's: {report['config_diff']}")
    print(
        f"accuracy {summary['accuracy']:.0%} (baseline {baseline['baseline_accuracy']:.0%}, "
        f"fails below {threshold:.0%}); answer cost ${report['answer_cost_usd'] or 0:.4f}; "
        f"{'PASS' if passed else 'FAIL'}"
    )
    return 0 if passed else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gated CI eval on a fixed dev subset.")
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="run the subset and compare with the baseline")
    r.add_argument("--baseline", type=Path, default=BASELINE)
    r.add_argument("--out", type=Path, default=OUT)
    r.add_argument("--concurrency", type=int, default=None)
    b = sub.add_parser("baseline", help="write the baseline file from a results file")
    b.add_argument("--source", type=Path, default=SOURCE)
    b.add_argument("--max-drop", type=float, default=MAX_DROP)
    b.add_argument("--out", type=Path, default=BASELINE)
    args = parser.parse_args(argv)
    configure_cli_logging(get_settings().log_level)

    if args.command == "baseline":
        results = json.loads(args.source.read_text(encoding="utf-8"))
        name = args.source.relative_to(ROOT) if args.source.is_relative_to(ROOT) else args.source
        baseline = make_baseline(results, str(name), args.max_drop)
        args.out.parent.mkdir(exist_ok=True)
        args.out.write_text(json.dumps(baseline, indent=2) + "\n", encoding="utf-8")
        n, acc = len(baseline["question_ids"]), baseline["baseline_accuracy"]
        print(
            f"wrote {args.out.name}: {n} questions, baseline {acc:.0%}, "
            f"max drop {args.max_drop:.0%}"
        )
        return 0
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    return run(baseline, args.concurrency or get_settings().eval_concurrency, args.out)


if __name__ == "__main__":
    sys.exit(main())
