"""Find train/test overlap before tuning.

Kept apart from the scoring modules, whose bytes identify saved runs.
"""

from .data import judgments_with_ids, read_rows


def check_split(folder):
    """Raise when a query ID is in both qrels files, naming the shared IDs.

    Does nothing without qrels/test.tsv, which tuning does not need.
    """
    test = folder / "qrels/test.tsv"
    if not test.is_file():
        return
    docs = read_rows(folder / "corpus.jsonl")
    queries = read_rows(folder / "queries.jsonl")
    _, train_ids = judgments_with_ids(folder / "qrels/train.tsv", docs, queries)
    _, test_ids = judgments_with_ids(test, docs, queries)
    shared = sorted(train_ids & test_ids)
    if shared:
        names = ", ".join(repr(query_id) for query_id in shared[:5])
        more = f" and {len(shared) - 5} more" if len(shared) > 5 else ""
        raise ValueError(f"overlapping train and test query IDs: {names}{more}")
