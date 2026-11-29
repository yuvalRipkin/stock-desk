"""Paired significance tests over questions, for comparing results files.

Usage:
    uv run python -m stockdesk.evals.stats results/<a>.json [results/<b>.json] [--metric correct]

One file: the metric's mean with a 95% bootstrap CI over questions. Two files (same questions):
also B - A paired over questions: the difference with a 95% bootstrap CI, questions up / down,
and an exact McNemar test.

Why over questions: the "± std" in results files is run-to-run std, the spread across reruns of
the same questions. It measures nondeterminism (model and judge), not how much a score depends
on which questions happen to be in the split, which dominates at 30 questions. Pure functions
apart from main(); no LLM calls.

- A question's score is its mean over runs (correct in 2 of 3 runs = 0.667).
- Bootstrap: resample questions with replacement (10,000 resamples, fixed seed); the CI is the
  2.5th-97.5th percentile of the resampled means (or mean differences, resampling the same
  questions for A and B).
- McNemar: on majority-of-runs outcomes (score > 0.5), an exact two-sided binomial test on the
  questions only one of A and B gets right.
"""

import argparse
import json
import math
import random
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

N_RESAMPLES = 10_000
SEED = 0
LEVEL = 0.95
METRICS = ("correct", "page_hit", "evidence_hit", "refusal")


class QuestionMismatch(ValueError):
    """The two results files do not hold the same questions."""


def per_question(results: dict, metric: str = "correct") -> dict[str, float]:
    """Each question's mean of a record flag over runs (an errored record counts as False)."""
    if metric not in METRICS:
        raise ValueError(f"unknown metric {metric!r}; expected one of {METRICS}")
    values: dict[str, list[bool]] = {}
    for run in results["runs"]:
        for r in run["records"]:
            values.setdefault(r["id"], []).append(bool(r[metric]))
    return {qid: sum(v) / len(v) for qid, v in sorted(values.items())}


def _quantile(ordered: list[float], q: float) -> float:
    """Linear-interpolated quantile (0-1) of a sorted list."""
    pos = (len(ordered) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def bootstrap_ci(
    values: list[float], n_resamples: int = N_RESAMPLES, seed: int = SEED, level: float = LEVEL
) -> tuple[float, float]:
    """CI of the mean of values, resampling them with replacement."""
    if not values:
        raise ValueError("no values")
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(n_resamples))
    tail = (1 - level) / 2
    return _quantile(means, tail), _quantile(means, 1 - tail)


def majority(scores: dict[str, float]) -> dict[str, bool]:
    """Majority-of-runs outcome per question: True if the score is above 0.5 (a tie is False)."""
    return {qid: s > 0.5 for qid, s in scores.items()}


def mcnemar_exact(a: dict[str, bool], b: dict[str, bool]) -> tuple[int, int, float]:
    """(questions only A gets, questions only B gets, exact two-sided p-value)."""
    a_only = sum(a[q] and not b[q] for q in a)
    b_only = sum(b[q] and not a[q] for q in a)
    n = a_only + b_only
    if n == 0:
        return a_only, b_only, 1.0
    tail = sum(math.comb(n, k) for k in range(min(a_only, b_only) + 1)) / 2**n
    return a_only, b_only, min(1.0, 2 * tail)


@dataclass(frozen=True)
class Confidence:
    n: int  # questions
    mean: float
    ci: tuple[float, float]


@dataclass(frozen=True)
class Comparison:
    n: int  # questions
    mean_a: float
    mean_b: float
    diff: float  # B - A
    ci: tuple[float, float]  # of diff
    up: int  # questions where B's mean over runs is higher
    down: int
    a_only: int  # McNemar discordant pairs (majority of runs)
    b_only: int
    p_value: float


def confidence(scores: dict[str, float], **kwargs) -> Confidence:
    """Mean of per-question scores with its bootstrap CI over questions."""
    values = list(scores.values())
    return Confidence(
        n=len(values), mean=statistics.mean(values), ci=bootstrap_ci(values, **kwargs)
    )


def compare(a: dict[str, float], b: dict[str, float], **kwargs) -> Comparison:
    """B - A, paired over questions. Raises QuestionMismatch if the question sets differ."""
    if set(a) != set(b):
        only_a, only_b = len(set(a) - set(b)), len(set(b) - set(a))
        raise QuestionMismatch(f"different questions: {only_a} only in A, {only_b} only in B")
    ids = sorted(a)
    diffs = [b[q] - a[q] for q in ids]
    a_only, b_only, p = mcnemar_exact(majority(a), majority(b))
    return Comparison(
        n=len(ids),
        mean_a=statistics.mean(a[q] for q in ids),
        mean_b=statistics.mean(b[q] for q in ids),
        diff=statistics.mean(diffs),
        ci=bootstrap_ci(diffs, **kwargs),
        up=sum(d > 0 for d in diffs),
        down=sum(d < 0 for d in diffs),
        a_only=a_only,
        b_only=b_only,
        p_value=p,
    )


def question_cis(results: dict) -> dict[str, dict[str, float]]:
    """95% CI over questions of each rate metric, for writing into a results file."""
    out = {}
    for name, metric in (
        ("accuracy", "correct"),
        ("page_hit_rate", "page_hit"),
        ("evidence_hit_rate", "evidence_hit"),
        ("refusal_rate", "refusal"),
    ):
        c = confidence(per_question(results, metric))
        out[name] = {"mean": c.mean, "ci_low": c.ci[0], "ci_high": c.ci[1]}
    return out


# --- command ----------------------------------------------------------------------------------


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def _pts(x: float) -> str:
    return f"{x * 100:+.1f}".replace("-", "−")


def run_std(results: dict, metric: str) -> float | None:
    """Run-to-run std of the metric's rate, from the per-run records."""
    rates = [
        sum(bool(r[metric]) for r in run["records"]) / len(run["records"])
        for run in results["runs"]
    ]
    return statistics.stdev(rates) if len(rates) > 1 else None


def describe(name: str, results: dict, metric: str) -> str:
    c = confidence(per_question(results, metric))
    std = run_std(results, metric)
    std_text = f", run-to-run std {std * 100:.1f}" if std is not None else ""
    return (
        f"{name} ({results.get('split') or 'dev'}, {c.n} questions x {len(results['runs'])} runs): "
        f"{metric} {_pct(c.mean)} [95% CI {_pct(c.ci[0])}–{_pct(c.ci[1])}]{std_text}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bootstrap CIs and McNemar test over questions.")
    parser.add_argument("paths", nargs="+", type=Path, help="one or two results/<name>.json")
    parser.add_argument("--metric", choices=METRICS, default="correct", help="default: correct")
    args = parser.parse_args(argv)
    if len(args.paths) > 2:
        parser.error("give one or two results files")

    loaded = [(p.stem, json.loads(p.read_text(encoding="utf-8"))) for p in args.paths]
    for name, results in loaded:
        print(describe(name, results, args.metric))
    if len(loaded) == 2:
        (name_a, a), (name_b, b) = loaded
        try:
            c = compare(per_question(a, args.metric), per_question(b, args.metric))
        except QuestionMismatch as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        print(
            f"{name_b} − {name_a}: {_pts(c.diff)} points [95% CI {_pts(c.ci[0])} to "
            f"{_pts(c.ci[1])}]; questions up {c.up}, down {c.down}; McNemar (majority of runs): "
            f"{c.b_only} only B, {c.a_only} only A, p = {c.p_value:.3f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
