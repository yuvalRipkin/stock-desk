"""Validate the LLM judge against human labels.

Usage:
    uv run python -m stockdesk.evals.judge_validation sample   # writes results/judge_validation.csv
    uv run python -m stockdesk.evals.judge_validation score    # reads it, writes .json

sample: draws N graded answers (default 80) from the source results files (013 and 016), half
with a "correct" judge verdict and half "incorrect", with a fixed seed. Only answers the judge
actually graded are eligible: refusals are marked incorrect in code without calling the judge,
and errored records have no verdict. At most one record per (file, question, verdict) is
eligible (a random run), so no answer is labeled twice. Within each verdict, the sample is split
across the files in proportion to their eligible records. The CSV holds id
(<file>:run<k>:<financebench id>), question, gold_answer, model_answer, judge_verdict and an
empty human_label column. Label each row true (correct) or false against the gold answer, using
the judge's rules (prompts.JUDGE_PROMPT); hide the judge_verdict column while labeling.

score: reads the labeled CSV and reports agreement, Cohen's kappa and the confusion matrix
(human x judge), overall and per file, plus precision of each judge verdict (the sample is
stratified by verdict, so agreement is not the judge's accuracy on the full population; the
per-verdict precision is). Unlabeled rows are an error unless --allow-partial.
"""

import argparse
import csv
import json
import random
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from stockdesk.data import ROOT, file_sha256

RESULTS_DIR = ROOT / "results"
SOURCES = ["013_test_final", "016_agent"]
CSV_PATH = RESULTS_DIR / "judge_validation.csv"
OUT_PATH = RESULTS_DIR / "judge_validation.json"
N_SAMPLES = 80
SEED = 0
COLUMNS = ["id", "question", "gold_answer", "model_answer", "judge_verdict", "human_label"]
TRUE_LABELS = {"true", "1", "yes", "y", "correct", "c"}
FALSE_LABELS = {"false", "0", "no", "n", "incorrect", "wrong", "i", "w"}


# --- sample -----------------------------------------------------------------------------------


def eligible(
    name: str, results: dict[str, Any], rng: random.Random
) -> dict[bool, list[dict[str, Any]]]:
    """Judge-graded records of one results file, one random run per (question, verdict)."""
    groups: dict[tuple[str, bool], list[dict[str, Any]]] = {}
    for run_idx, run in enumerate(results["runs"], 1):
        for r in run["records"]:
            if r["error"] is not None or r["answer"] is None or r["refusal"]:
                continue  # the judge never saw it
            row = {
                "id": f"{name}:run{run_idx}:{r['id']}",
                "question": r["question"],
                "gold_answer": r["gold_answer"],
                "model_answer": r["answer"],
                "judge_verdict": "true" if r["correct"] else "false",
                "human_label": "",
            }
            groups.setdefault((r["id"], bool(r["correct"])), []).append(row)
    out: dict[bool, list[dict[str, Any]]] = {True: [], False: []}
    for (_, verdict), rows in sorted(groups.items()):
        out[verdict].append(rng.choice(rows))
    return out


def allocate(total: int, sizes: dict[str, int]) -> dict[str, int]:
    """Split total across groups in proportion to sizes (largest remainder), capped by size."""
    pool = sum(sizes.values())
    if total > pool:
        raise ValueError(f"asked for {total} but only {pool} are eligible")
    quotas = {k: total * n / pool for k, n in sizes.items()}
    counts = {k: min(int(q), sizes[k]) for k, q in quotas.items()}
    by_remainder = sorted(sizes, key=lambda k: (-(quotas[k] - int(quotas[k])), k))
    while sum(counts.values()) < total:
        for k in by_remainder:
            if sum(counts.values()) < total and counts[k] < sizes[k]:
                counts[k] += 1
    return counts


def sample(
    sources: dict[str, dict[str, Any]], n: int = N_SAMPLES, seed: int = SEED
) -> list[dict[str, Any]]:
    """n rows, half per judge verdict (the odd one to "correct"), shuffled; deterministic."""
    rng = random.Random(seed)
    pools = {name: eligible(name, results, rng) for name, results in sources.items()}
    rows = []
    for verdict, want in ((True, n - n // 2), (False, n // 2)):
        counts = allocate(want, {name: len(p[verdict]) for name, p in pools.items()})
        for name, k in counts.items():
            rows += rng.sample(pools[name][verdict], k)
    rng.shuffle(rows)
    return rows


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


# --- score ------------------------------------------------------------------------------------


def parse_label(value: str) -> bool | None:
    """True / False for a label, None if empty. Raises ValueError for anything else."""
    v = value.strip().lower()
    if not v:
        return None
    if v in TRUE_LABELS:
        return True
    if v in FALSE_LABELS:
        return False
    raise ValueError(f"unrecognized label {value!r}; use true or false")


def cohen_kappa(pairs: list[tuple[bool, bool]]) -> float | None:
    """Cohen's kappa of two binary raters; None if chance agreement is 1 (one class only)."""
    n = len(pairs)
    if n == 0:
        return None
    observed = sum(h == j for h, j in pairs) / n
    p_h = sum(h for h, _ in pairs) / n
    p_j = sum(j for _, j in pairs) / n
    expected = p_h * p_j + (1 - p_h) * (1 - p_j)
    return None if expected == 1 else (observed - expected) / (1 - expected)


def agreement_stats(pairs: list[tuple[bool, bool]]) -> dict[str, Any]:
    """Agreement, kappa, confusion matrix and per-verdict precision of (human, judge) pairs."""
    n = len(pairs)
    judged_true = [h for h, j in pairs if j]
    judged_false = [h for h, j in pairs if not j]
    return {
        "n": n,
        "agreement": sum(h == j for h, j in pairs) / n if n else None,
        "cohen_kappa": cohen_kappa(pairs),
        "confusion": {
            f"human_{str(h).lower()}_judge_{str(j).lower()}": sum(p == (h, j) for p in pairs)
            for h in (True, False)
            for j in (True, False)
        },
        # of answers the judge called correct, the share a human also calls correct (and the
        # same for "incorrect"): unaffected by the 50/50 stratification
        "judge_correct_precision": sum(judged_true) / len(judged_true) if judged_true else None,
        "judge_incorrect_precision": (
            sum(not h for h in judged_false) / len(judged_false) if judged_false else None
        ),
    }


def score(rows: list[dict[str, Any]], allow_partial: bool = False) -> dict[str, Any]:
    """The validation report for labeled rows. Raises ValueError on unlabeled rows (unless
    allow_partial) or bad labels."""
    labeled, unlabeled = [], []
    for row in rows:
        label = parse_label(row["human_label"])
        if label is None:
            unlabeled.append(row["id"])
            continue
        judge = parse_label(row["judge_verdict"])
        if judge is None:
            raise ValueError(f"{row['id']}: empty judge_verdict")
        labeled.append((row["id"], label, judge))
    if unlabeled and not allow_partial:
        raise ValueError(f"{len(unlabeled)} rows have no human_label, e.g. {unlabeled[:3]}")
    if not labeled:
        raise ValueError("no labeled rows")

    by_source: dict[str, list[tuple[bool, bool]]] = {}
    for row_id, h, j in labeled:
        by_source.setdefault(row_id.split(":", 1)[0], []).append((h, j))
    return {
        **agreement_stats([(h, j) for _, h, j in labeled]),
        "unlabeled": len(unlabeled),
        "by_source": {name: agreement_stats(pairs) for name, pairs in sorted(by_source.items())},
        "disagreements": [
            {"id": row_id, "human": h, "judge": j} for row_id, h, j in labeled if h != j
        ],
    }


def read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if rows and set(COLUMNS) - set(rows[0]):
        raise ValueError(f"{path.name} is missing columns {sorted(set(COLUMNS) - set(rows[0]))}")
    return rows


# --- command ----------------------------------------------------------------------------------


def _fmt(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate the LLM judge against human labels.")
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sample", help="write the CSV to label")
    s.add_argument("--n", type=int, default=N_SAMPLES)
    s.add_argument("--seed", type=int, default=SEED)
    s.add_argument("--csv", type=Path, default=CSV_PATH)
    s.add_argument("--force", action="store_true", help="overwrite an existing CSV (and labels)")
    c = sub.add_parser("score", help="score the labeled CSV")
    c.add_argument("--csv", type=Path, default=CSV_PATH)
    c.add_argument("--out", type=Path, default=OUT_PATH)
    c.add_argument("--allow-partial", action="store_true", help="score only the labeled rows")
    args = parser.parse_args(argv)

    if args.command == "sample":
        if args.csv.exists() and not args.force:
            print(
                f"error: {args.csv.name} exists (it may hold labels); use --force", file=sys.stderr
            )
            return 1
        sources = {
            name: json.loads((RESULTS_DIR / f"{name}.json").read_text(encoding="utf-8"))
            for name in SOURCES
        }
        rows = sample(sources, args.n, args.seed)
        write_csv(rows, args.csv)
        counts = Counter((r["id"].split(":", 1)[0], r["judge_verdict"]) for r in rows)
        print(f"wrote {len(rows)} rows to {args.csv.name}: {dict(sorted(counts.items()))}")
        return 0

    try:
        report = score(read_csv(args.csv), args.allow_partial)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    report = {
        "timestamp": datetime.now(UTC).isoformat(),
        "csv": args.csv.name,
        "csv_sha256": file_sha256(args.csv),
        "sources": SOURCES,
        **report,
    }
    tmp = args.out.with_suffix(".json.part")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmp.replace(args.out)
    m = report["confusion"]
    print(f"n={report['n']} (unlabeled {report['unlabeled']})")
    print(f"agreement {_fmt(report['agreement'])}, Cohen's kappa {_fmt(report['cohen_kappa'])}")
    print("                 judge true  judge false")
    print(f"  human true   {m['human_true_judge_true']:>10}  {m['human_true_judge_false']:>11}")
    print(f"  human false  {m['human_false_judge_true']:>10}  {m['human_false_judge_false']:>11}")
    print(
        f"judge 'correct' precision {_fmt(report['judge_correct_precision'])}, "
        f"'incorrect' precision {_fmt(report['judge_incorrect_precision'])}"
    )
    print(f"wrote {args.out.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
