"""Warn before tuning on too few queries.

Kept apart from the scoring modules, whose bytes identify saved runs.
"""

import sys

from .data import judgments, read_rows


def warn_if_small(folder, trials):
    """Warn on stderr when there are fewer training queries than trials.

    Every trial is scored on the same queries, so with few of them the best
    score can come from chance. The search still runs.
    """
    docs = read_rows(folder / "corpus.jsonl")
    queries = read_rows(folder / "queries.jsonl")
    count = len(judgments(folder / "qrels/train.tsv", docs, queries))
    if count >= trials:
        return
    noun = "query" if count == 1 else "queries"
    print(
        f"warning: {count} training {noun} for {trials} trials. The best recipe may "
        "only fit these queries. Add judged queries or lower --trials.",
        file=sys.stderr,
        flush=True,
    )
