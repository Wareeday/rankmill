"""Offline paired comparison of two saved test.json evaluation runs."""

import json
import math
import re
from pathlib import Path
from statistics import fmean

import numpy as np


DATASET_FIELDS = ("dataset", "test_dataset")
BOOTSTRAP_RESAMPLES = 2000


def _load_run(path: Path) -> tuple[dict[str, float], dict]:
    """Read selected scores and dataset fingerprints from the same snapshot."""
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
    return scores, {key: data[key] for key in DATASET_FIELDS if key in data}


def _check_same_dataset(
    first: Path, second: Path, first_meta: dict, second_meta: dict
) -> None:
    """Reject runs whose recorded dataset fingerprints differ.

    Older summaries may lack dataset or test_dataset. A field is only compared
    when both files record it, so those runs are still compared by query ID.
    """
    for key in DATASET_FIELDS:
        for path, meta in ((first, first_meta), (second, second_meta)):
            if key in meta and (
                not isinstance(meta[key], str) or not re.fullmatch(r"[0-9a-fA-F]{64}", meta[key])
            ):
                raise ValueError(f"{path}: invalid {key} fingerprint; expected 64 hex digits")
        if (
            key in first_meta
            and key in second_meta
            and first_meta[key].lower() != second_meta[key].lower()
        ):
            raise ValueError(
                f"mismatched {key}: {first} and {second} record different values "
                f"({first_meta[key]!r} and {second_meta[key]!r}); "
                "compare runs evaluated on the same dataset and judgments"
            )


def compare_test_runs(first: Path, second: Path, *, seed: int = 42) -> dict:
    """Compare two saved test.json files evaluated on the same dataset and judgments.

    When both files record dataset or test_dataset and the values differ, the
    comparison fails. Files that lack these fields (older summaries) are
    compared by query ID only. The paired percentile bootstrap resamples
    per-query differences and reports a 95% interval.
    """
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("bootstrap seed must be a nonnegative integer")
    first_scores, first_meta = _load_run(first)
    if first == second:
        second_scores, second_meta = first_scores, first_meta
    else:
        second_scores, second_meta = _load_run(second)
    _check_same_dataset(first, second, first_meta, second_meta)
    first_ids = set(first_scores)
    second_ids = set(second_scores)
    if first_ids != second_ids:
        only_first = len(first_ids - second_ids)
        only_second = len(second_ids - first_ids)
        raise ValueError(
            f"mismatched query sets ({only_first} only in {first}, {only_second} only in {second}); "
            "compare runs evaluated on the same dataset and judgments"
        )
    # Stable query order makes the seeded bootstrap independent of input row order.
    deltas = [second_scores[qid] - first_scores[qid] for qid in sorted(first_ids)]
    rng = np.random.default_rng(seed)
    values = np.array(deltas)
    bootstrap = [rng.choice(values, size=len(values)).mean() for _ in range(BOOTSTRAP_RESAMPLES)]
    wins = sum(delta > 0 for delta in deltas)
    losses = sum(delta < 0 for delta in deltas)
    ties = len(deltas) - wins - losses
    return {
        "queries": len(deltas),
        "first_ndcg": fmean(first_scores.values()),
        "second_ndcg": fmean(second_scores.values()),
        "delta": fmean(deltas),
        "interval": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "bootstrap_seed": seed,
        "wins": wins,
        "losses": losses,
        "ties": ties,
    }
