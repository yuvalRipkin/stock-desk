"""Check and use the re-judged verdicts (results/judge_v2/, from evals.rejudge).

    uv run python -m stockdesk.evals.judge_review consistency   # same answer, same verdict?
    uv run python -m stockdesk.evals.judge_review review        # results/judge_review.csv
    uv run python -m stockdesk.evals.judge_review compare       # key comparisons, v1 vs v2

consistency: identical or near-identical answers to the same question (whitespace- and
case-normalized text, fuzz ratio >= NEAR) must get the same verdict. Pairs are compared within
each results file (across its runs) and across files, and every disagreement is listed.

review: if results/judge_labels_draft.csv exists (draft human labels, keyed by the
judge_validation ids <file>:run<k>:<financebench id>), writes results/judge_review.csv: every
row where the draft label and the v2 verdict disagree, plus REVIEW_AGREEMENTS random agreements
(seed REVIEW_SEED), without the verdict, for a human to label.

compare: the README's key comparisons (013 vs 014, 022 vs 013, 016 vs 012) under the v1 and v2
verdicts, with the same paired statistics as evals.stats (bootstrap CI over questions, up /
down, McNemar), written to results/judge_v2/comparisons.json.
"""

import argparse
import csv
import json
import random
import sys
from itertools import combinations
from typing import Any

from rapidfuzz import fuzz

from stockdesk.answer_format import final_answer
from stockdesk.evals.runner import RESULTS_DIR, display_path
from stockdesk.evals.stats import Comparison, compare, confidence

NEAR = 97  # fuzz.ratio of normalized answers that counts as near-identical
VERDICTS_DIR = RESULTS_DIR / "judge_v2"
DRAFT_LABELS = RESULTS_DIR / "judge_labels_draft.csv"
REVIEW_CSV = RESULTS_DIR / "judge_review.csv"
REVIEW_AGREEMENTS = 10
REVIEW_SEED = 0
KEY_COMPARISONS = [  # (A, B): B - A, as in the README
    ("014_test_baseline", "013_test_final"),
    ("013_test_final", "022_test_agent"),
    ("012_prompt_v2", "016_agent"),
]


def normalize(text: str) -> str:
    return " ".join(text.lower().split())


def graded(name: str) -> list[dict[str, Any]]:
    """The answered records of one results file, each with its v1 and v2 verdict."""
    source = json.loads((RESULTS_DIR / f"{name}.json").read_text())
    verdicts = json.loads((VERDICTS_DIR / f"{name}.json").read_text())
    out = []
    for k, (run, new) in enumerate(zip(source["runs"], verdicts["runs"], strict=True), 1):
        for r, v in zip(run["records"], new, strict=True):
            assert r["id"] == v["id"], f"{name}: records out of order"
            if r["answer"] is None or r["error"] is not None or v["error"] is not None:
                continue
            out.append(
                {
                    "file": name,
                    "run": k,
                    "id": r["id"],
                    "question": r["question"],
                    "gold": r["gold_answer"],
                    "answer": r["answer"],
                    "norm": normalize(r["answer"]),
                    "v1": bool(r["correct"]),
                    "v2": bool(v["correct"]),
                    "reason": v["reason"],
                }
            )
    return out


def rejudged_names() -> list[str]:
    return sorted(
        p.stem for p in VERDICTS_DIR.glob("*.json") if p.stem not in ("comparisons", "consistency")
    )


# --- consistency ----------------------------------------------------------------------------


def inconsistencies(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pairs of (near-)identical answers to the same question with different v2 verdicts."""
    by_question: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_question.setdefault(r["id"], []).append(r)
    found = []
    for qid, group in sorted(by_question.items()):
        for a, b in combinations(group, 2):
            if a["v2"] == b["v2"]:
                continue
            score = 100.0 if a["norm"] == b["norm"] else fuzz.ratio(a["norm"], b["norm"])
            if score >= NEAR:
                found.append(
                    {
                        "id": qid,
                        "similarity": round(score, 1),
                        "within_file": a["file"] == b["file"],
                        "correct": f"{a['file']}:run{a['run']}"
                        if a["v2"]
                        else f"{b['file']}:run{b['run']}",
                        "wrong": f"{b['file']}:run{b['run']}"
                        if a["v2"]
                        else f"{a['file']}:run{a['run']}",
                        "final_answer": final_answer(a["answer"]) or a["answer"][-160:],
                        "reason_correct": a["reason"] if a["v2"] else b["reason"],
                        "reason_wrong": b["reason"] if a["v2"] else a["reason"],
                    }
                )
    return found


def pair_counts(records: list[dict[str, Any]]) -> dict[str, int]:
    """How many (near-)identical answer pairs were checked, within files and across."""
    by_question: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_question.setdefault(r["id"], []).append(r)
    within = across = 0
    for group in by_question.values():
        for a, b in combinations(group, 2):
            if a["norm"] == b["norm"] or fuzz.ratio(a["norm"], b["norm"]) >= NEAR:
                if a["file"] == b["file"]:
                    within += 1
                else:
                    across += 1
    return {"within_file": within, "across_files": across}


# --- review sheet ---------------------------------------------------------------------------


def review_rows(draft: list[dict[str, str]], seed: int = REVIEW_SEED) -> list[dict[str, str]]:
    """Every disagreement between the draft labels and v2, plus REVIEW_AGREEMENTS agreements."""
    from stockdesk.evals.judge_validation import parse_label

    verdict: dict[str, dict[str, Any]] = {}
    for name in {row["id"].split(":")[0] for row in draft}:
        for r in graded(name):
            verdict[f"{name}:run{r['run']}:{r['id']}"] = r
    disagree: list[dict[str, str]] = []
    agree: list[dict[str, str]] = []
    for row in draft:
        label = parse_label(row.get("human_label", ""))
        found = verdict.get(row["id"])
        if found is None or label is None:
            continue
        sheet = {
            "id": row["id"],
            "question": found["question"],
            "gold": found["gold"],
            "final_answer": final_answer(found["answer"]) or found["answer"],
            "draft_label": str(label).lower(),
            "note": row.get("note", ""),
            "human_label": "",
        }
        (agree if label == found["v2"] else disagree).append(sheet)
    rng = random.Random(seed)
    sample = rng.sample(agree, min(REVIEW_AGREEMENTS, len(agree)))
    rows = disagree + sample
    rng.shuffle(rows)  # disagreements are not grouped together, so they don't stand out
    return rows


# --- comparisons ----------------------------------------------------------------------------


def scores(name: str, key: str) -> dict[str, float]:
    """Per-question mean of a verdict over runs (an errored record counts as wrong)."""
    source = json.loads((RESULTS_DIR / f"{name}.json").read_text())
    verdicts = json.loads((VERDICTS_DIR / f"{name}.json").read_text())
    values: dict[str, list[bool]] = {}
    for run, new in zip(source["runs"], verdicts["runs"], strict=True):
        for r, v in zip(run["records"], new, strict=True):
            values.setdefault(r["id"], []).append(
                bool(r["correct"] if key == "v1" else v["correct"])
            )
    return {q: sum(v) / len(v) for q, v in sorted(values.items())}


def comparison_dict(c: Comparison) -> dict[str, Any]:
    return {
        "a": c.mean_a,
        "b": c.mean_b,
        "diff": c.diff,
        "ci": list(c.ci),
        "up": c.up,
        "down": c.down,
        "p_value": c.p_value,
    }


def key_comparisons() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for a, b in KEY_COMPARISONS:
        entry: dict[str, Any] = {}
        for key in ("v1", "v2"):
            sa, sb = scores(a, key), scores(b, key)
            ca, cb = confidence(sa), confidence(sb)
            entry[key] = {
                **comparison_dict(compare(sa, sb)),
                "ci_a": list(ca.ci),
                "ci_b": list(cb.ci),
            }
        out[f"{b} vs {a}"] = entry
    return out


# --- command --------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check and use the re-judged verdicts.")
    parser.add_argument("command", choices=["consistency", "review", "compare"])
    args = parser.parse_args(argv)
    names = rejudged_names()
    if args.command == "consistency":
        records = [r for name in names for r in graded(name)]
        found = inconsistencies(records)
        counts = pair_counts(records)
        print(
            f"{len(records)} graded answers in {len(names)} files; (near-)identical pairs "
            f"checked: {counts['within_file']} within a file, {counts['across_files']} across"
        )
        print(f"pairs with different v2 verdicts: {len(found)}")
        for f in found:
            where = "same file" if f["within_file"] else "across files"
            print(
                f"  {f['id']} ({where}, similarity {f['similarity']}): correct in "
                f"{f['correct']}, wrong in {f['wrong']}\n    answer: {f['final_answer'][:150]}"
                f"\n    correct: {f['reason_correct'][:160]}"
                f"\n    wrong:   {f['reason_wrong'][:160]}"
            )
        out = VERDICTS_DIR / "consistency.json"
        out.write_text(
            json.dumps({"near": NEAR, "pairs": counts, "inconsistent": found}, indent=1) + "\n"
        )
        print(f"wrote {display_path(out)}")
    elif args.command == "review":
        if not DRAFT_LABELS.exists():
            print(f"{display_path(DRAFT_LABELS)} does not exist: nothing to review")
            return 0
        with DRAFT_LABELS.open(newline="", encoding="utf-8") as fh:
            draft = list(csv.DictReader(fh))
        rows = review_rows(draft)
        columns = ["id", "question", "gold", "final_answer", "draft_label", "note", "human_label"]
        with REVIEW_CSV.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {display_path(REVIEW_CSV)}: {len(rows)} rows")
    else:
        result = key_comparisons()
        out = VERDICTS_DIR / "comparisons.json"
        out.write_text(json.dumps(result, indent=1) + "\n")
        for label, entry in result.items():
            for key in ("v1", "v2"):
                c = entry[key]
                print(
                    f"{label} [{key}]: {c['a']:.1%} -> {c['b']:.1%}, diff {c['diff'] * 100:+.1f} "
                    f"[{c['ci'][0] * 100:+.1f}, {c['ci'][1] * 100:+.1f}], up {c['up']} / down "
                    f"{c['down']}, p = {c['p_value']:.3f}"
                )
        print(f"wrote {display_path(out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
