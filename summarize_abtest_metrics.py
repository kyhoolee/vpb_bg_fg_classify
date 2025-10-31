"""Summarize foreground/background A/B test results.

Reads the TSV produced by ``vad_fg_bg_abtest.py`` (optionally enriched by
``add_pseudo_labels.py``) and aggregates confusion-matrix statistics for each
algorithm, per file and overall. Pseudo labels are treated as the ground truth.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, Tuple


AlgoCounters = Dict[str, Counter]


def parse_bool(value: str) -> bool:
    """Convert a TSV string field containing 0/1 into a boolean."""

    try:
        return bool(int(value))
    except (TypeError, ValueError):
        raise ValueError(f"Expected 0/1 value, got {value!r}") from None


def update_confusion(counter: Counter, truth: bool, pred: bool) -> None:
    """Increment confusion-matrix counts for a single prediction."""

    if truth and pred:
        counter["tp"] += 1
    elif truth and not pred:
        counter["fn"] += 1
    elif not truth and pred:
        counter["fp"] += 1
    else:
        counter["tn"] += 1


def compute_metrics(counter: Counter) -> Dict[str, float]:
    """Derive accuracy/precision/recall/F1 from confusion counts."""

    tp = counter.get("tp", 0)
    fn = counter.get("fn", 0)
    fp = counter.get("fp", 0)
    tn = counter.get("tn", 0)
    total = tp + fn + fp + tn

    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return {
        "total": total,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def summarize(rows: Iterable[dict]) -> Dict[str, Dict[str, AlgoCounters]]:
    """Aggregate per-file and overall counters for each algorithm."""

    algos = {
        "baseline": "fg_baseline",
        "fixed": "fg_fixed",
    }

    per_algo: Dict[str, Dict[str, AlgoCounters]] = {}
    for algo_name in algos:
        per_algo[algo_name] = {
            "overall": Counter(),
            "files": defaultdict(Counter),
        }

    for row in rows:
        if "pseudo_label" not in row:
            raise KeyError("Missing 'pseudo_label' column. Run add_pseudo_labels.py first.")

        truth = parse_bool(row["pseudo_label"])
        file_id = row["file"]

        for algo_name, column in algos.items():
            pred = parse_bool(row[column])
            counters = per_algo[algo_name]
            update_confusion(counters["overall"], truth, pred)
            update_confusion(counters["files"][file_id], truth, pred)

    return per_algo


def format_counter(counter: Counter) -> str:
    metrics = compute_metrics(counter)
    return (
        f"TP={metrics['tp']} FP={metrics['fp']} FN={metrics['fn']} TN={metrics['tn']} | "
        f"acc={metrics['accuracy']:.3f} prec={metrics['precision']:.3f} "
        f"rec={metrics['recall']:.3f} f1={metrics['f1']:.3f} "
        f"n={metrics['total']}"
    )


def write_summary(path: Path, per_algo: Dict[str, Dict[str, AlgoCounters]]) -> None:
    fieldnames = [
        "algorithm",
        "file",
        "tp",
        "fp",
        "fn",
        "tn",
        "total",
        "accuracy",
        "precision",
        "recall",
        "f1",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for algo_name, counters in per_algo.items():
            per_file = counters["files"]
            for file_id in sorted(per_file):
                metrics = compute_metrics(per_file[file_id])
                writer.writerow({
                    "algorithm": algo_name,
                    "file": file_id,
                    "tp": metrics["tp"],
                    "fp": metrics["fp"],
                    "fn": metrics["fn"],
                    "tn": metrics["tn"],
                    "total": metrics["total"],
                    "accuracy": f"{metrics['accuracy']:.6f}",
                    "precision": f"{metrics['precision']:.6f}",
                    "recall": f"{metrics['recall']:.6f}",
                    "f1": f"{metrics['f1']:.6f}",
                })
            metrics = compute_metrics(counters["overall"])
            writer.writerow({
                "algorithm": algo_name,
                "file": "ALL",
                "tp": metrics["tp"],
                "fp": metrics["fp"],
                "fn": metrics["fn"],
                "tn": metrics["tn"],
                "total": metrics["total"],
                "accuracy": f"{metrics['accuracy']:.6f}",
                "precision": f"{metrics['precision']:.6f}",
                "recall": f"{metrics['recall']:.6f}",
                "f1": f"{metrics['f1']:.6f}",
            })


def load_rows(path: Path) -> Tuple[list[dict], list[str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        rows = list(reader)
        if reader.fieldnames is None:
            raise ValueError("Input TSV has no header row")
        return rows, reader.fieldnames


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "csv_path",
        nargs="?",
        default=Path(__file__).resolve().parent / "out" / "fg_bg_abtest.csv",
        type=Path,
        help="Path to the TSV file produced by vad_fg_bg_abtest.py",
    )
    parser.add_argument(
        "--out",
        default=None,
        type=Path,
        help="Optional path for writing the TSV summary output",
    )
    args = parser.parse_args()

    rows, fieldnames = load_rows(args.csv_path)
    if "pseudo_label" not in fieldnames:
        raise SystemExit(
            "pseudo_label column not found. Run add_pseudo_labels.py to generate pseudo labels first."
        )

    per_algo = summarize(rows)

    out_path = args.out or (args.csv_path.parent / "fg_bg_abtest_summary.tsv")
    write_summary(out_path, per_algo)
    print(f"Summary written to {out_path}")

    for algo_name, counters in per_algo.items():
        print(f"\nAlgorithm: {algo_name}")
        per_file = counters["files"]
        for file_id in sorted(per_file):
            print(f"  {file_id}: {format_counter(per_file[file_id])}")
        print(f"  Overall: {format_counter(counters['overall'])}")


if __name__ == "__main__":
    main()
