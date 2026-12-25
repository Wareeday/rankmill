"""Offline paired comparison of two saved test.json evaluation runs."""

import csv
import json
import math
from pathlib import Path
from statistics import fmean


def _load_selected_scores(path: Path) -> dict[str, float]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("results"), list):
        raise ValueError(f"{path}: expected a test.json object with a results list")
    results = data["results"]
    if not results:
        raise ValueError(f"{path}: results list is empty")
    scores: dict[str, float] = {}
    for index, row in enumerate(results, 1):
        if not isinstance(row, dict):
            raise ValueError(f"{path}: result row {index} must be an object")
        query_id = row.get("id")
        if not isinstance(query_id, str) or not query_id:
            raise ValueError(f"{path}: result row {index} is missing a query id")
        if query_id in scores:
            raise ValueError(f"{path}: duplicate query id {query_id!r}")
        score = row.get("selected")
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
            raise ValueError(f"{path}: result row {index} has an invalid selected score")
        if not 0.0 <= float(score) <= 1.0:
            raise ValueError(
                f"{path}: result row {index} selected nDCG score {score!r} is outside [0, 1]"
            )
        scores[query_id] = float(score)
    return scores


DATASET_FIELDS = ("dataset", "test_dataset")


def _load_dataset_metadata(path: Path) -> dict:
    """Return the dataset fingerprints a test.json records, if it has them."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return {key: data[key] for key in DATASET_FIELDS if key in data}


def _check_same_dataset(first: Path, second: Path) -> None:
    """Reject runs whose recorded dataset fingerprints differ.

    Older summaries may lack dataset or test_dataset. A field is only compared
    when both files record it, so those runs are still compared by query ID.
    """
    first_meta = _load_dataset_metadata(first)
    second_meta = _load_dataset_metadata(second)
    for key in DATASET_FIELDS:
        if (
            key in first_meta
            and key in second_meta
            and first_meta[key] != second_meta[key]
        ):
            raise ValueError(
                f"mismatched {key}: {first} and {second} record different values "
                f"({first_meta[key]!r} and {second_meta[key]!r}); "
                "compare runs evaluated on the same dataset and judgments"
            )


def compare_test_runs(first: Path, second: Path, *, csv_path: Path | None = None) -> dict:
    """Compare two saved test.json files evaluated on the same dataset and judgments.

    When both files record dataset or test_dataset and the values differ, the
    comparison fails. Files that lack these fields (older summaries) are
    compared by query ID only.
    """
    first_scores = _load_selected_scores(first)
    second_scores = _load_selected_scores(second)
    _check_same_dataset(first, second)
    first_ids = set(first_scores)
    second_ids = set(second_scores)
    if first_ids != second_ids:
        only_first = len(first_ids - second_ids)
        only_second = len(second_ids - first_ids)
        raise ValueError(
            f"mismatched query sets ({only_first} only in {first}, {only_second} only in {second}); "
            "compare runs evaluated on the same dataset and judgments"
        )
    deltas = [second_scores[qid] - first_scores[qid] for qid in first_scores]
    if csv_path is not None:
        with csv_path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["query_id", "first_ndcg", "second_ndcg", "delta"])
            for qid, delta in zip(first_scores, deltas):
                writer.writerow([qid, first_scores[qid], second_scores[qid], delta])
    wins = sum(delta > 0 for delta in deltas)
    losses = sum(delta < 0 for delta in deltas)
    ties = len(deltas) - wins - losses
    return {
        "queries": len(deltas),
        "first_ndcg": fmean(first_scores.values()),
        "second_ndcg": fmean(second_scores.values()),
        "delta": fmean(deltas),
        "wins": wins,
        "losses": losses,
        "ties": ties,
    }
