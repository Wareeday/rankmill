import hashlib
import json
import math
import os
import secrets
import stat
from dataclasses import asdict
from pathlib import Path
from statistics import fmean
from time import monotonic

import numpy as np

from .data import fingerprint, holdout_fingerprint, judgments, judgments_with_ids, read_rows
from .ranking import Index, Recipe
from .strategy import propose


def metrics(ranked, labels):
    """nDCG@10 and recall of a ranked list against graded labels.

    Repeated document IDs keep their rank but earn no additional gain.

    A query with no positive labels (no judgments, or every grade 0)
    returns (0.0, 0.0) instead of raising ZeroDivisionError: there is no
    ranking signal to measure, and one such query must not kill a whole
    evaluation. Relevance grades must be finite and nonnegative.
    """
    for doc_id, grade in labels.items():
        try:
            finite = math.isfinite(grade)
        except (OverflowError, TypeError):
            finite = False
        if not finite or grade < 0:
            raise ValueError(
                f"invalid relevance grade for document {doc_id!r}: {grade!r}; "
                "expected a finite, nonnegative grade"
            )

    seen = set()
    gains = []
    for rank, doc_id in enumerate(ranked[:10], start=1):
        try:
            gain = 0 if doc_id in seen else labels.get(doc_id, 0)
        except TypeError as exc:
            raise ValueError(
                f"invalid document ID at rank {rank}: {doc_id!r}; expected a hashable ID"
            ) from exc
        gains.append(gain)
        seen.add(doc_id)
    ideal = sorted(labels.values(), reverse=True)[:10]

    def dcg(values):
        return sum(v / math.log2(i + 2) for i, v in enumerate(values))

    # A grade of 0 means judged and not relevant: it must not dilute
    # recall, which counts how many relevant documents were found.
    relevant = sum(1 for grade in labels.values() if grade > 0)
    ideal_dcg = dcg(ideal)
    if not relevant or ideal_dcg == 0:
        return 0.0, 0.0
    return dcg(gains) / ideal_dcg, sum(g > 0 for g in gains) / relevant


def evaluate(index, features, labels, recipe):
    return {
        q: metrics(index.top(features[q], recipe), truth) for q, truth in labels.items()
    }


def _open_temp(directory, name):
    """Open a unique temp file with the permissions a new output gets.

    Creating with 0o666 lets the OS apply the process umask and the
    directory's default ACL, without changing the process-wide umask.
    """
    for _ in range(100):
        temp = directory / f".{name}.{secrets.token_hex(8)}.tmp"
        try:
            return os.open(temp, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o666), temp
        except FileExistsError:
            continue
    raise FileExistsError(f"{directory}: could not create a temporary file for {name}")


def save(path, data):
    if path.is_symlink():
        raise ValueError(f"{path}: refusing to save through a symlink")
    mode = stat.S_IMODE(path.stat().st_mode) if path.exists() else None
    fd, temp = _open_temp(path.parent, path.name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            if mode is not None:
                os.chmod(temp, mode)
            stream.write(json.dumps(data, indent=2) + "\n")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def engine_id():
    # data.py decides how corpus rows and qrels are parsed, so a change
    # there can change the training labels: old runs must not resume.
    files = ("ranking.py", "strategy.py", "experiment.py", "data.py")
    digest = hashlib.sha256()
    for name in files:
        digest.update(Path(__file__).with_name(name).read_bytes())
    return digest.hexdigest()


def trial_cap_reached(run, trials):
    completed = len(run["trials"])
    if completed < trials:
        return False
    unit = "trial" if completed == 1 else "trials"
    print(
        f"{completed} {unit} already completed. No new trials for --trials {trials}. "
        f"Raise --trials above {completed} to continue."
    )
    return True


def tune(folder, out, trials, seed):
    if seed < 0:
        raise ValueError("seed must be nonnegative")

    if trials < 1:
        raise ValueError("trials must be positive")
    out.mkdir(exist_ok=True, parents=True)
    if (out / "night.sqlite").exists():
        raise ValueError("use a separate output directory for tune")
    state = out / "run.json"
    meta = {"dataset": fingerprint(folder), "seed": seed, "engine": engine_id()}
    run = json.loads(state.read_text()) if state.exists() else {**meta, "trials": []}
    if any(run[k] != v for k, v in meta.items()):
        raise ValueError(
            "dataset, seed or engine changed, use another output directory"
        )
    if trial_cap_reached(run, trials):
        save(out / "recipe.json", run["best"])
        print("Best:", run["best"])
        return
    history = {Recipe(**row["recipe"]): row["ndcg"] for row in run["trials"]}
    docs = read_rows(folder / "corpus.jsonl")
    queries = read_rows(folder / "queries.jsonl")
    labels = judgments(folder / "qrels/train.tsv", docs, queries)
    print(f"{len(docs)} documents | {len(labels)} training queries", flush=True)
    index = Index(docs)
    features = {q: index.prepare(queries[q]["text"]) for q in labels}
    for number in range(len(history) + 1, trials + 1):
        recipe = propose(history.copy(), seed)
        start = monotonic()
        scores = evaluate(index, features, labels, recipe)
        ndcg, recall = map(fmean, zip(*scores.values()))
        improved = ndcg > max(history.values(), default=-1)
        history[recipe] = ndcg
        row = dict(
            trial=number,
            recipe=asdict(recipe),
            ndcg=ndcg,
            recall=recall,
            seconds=round(monotonic() - start, 3),
            kept=improved,
        )
        run["trials"].append(row)
        run["best"] = asdict(max(history, key=history.get))
        save(state, run)
        print(
            f"{number:3d}  nDCG@10 {ndcg:.5f}  recall@10 {recall:.5f}  {'keep' if improved else 'skip'}  {recipe}",
            flush=True,
        )
    save(out / "recipe.json", run["best"])
    print("Best:", run["best"])


def load_run(folder, out):
    run = json.loads((out / "run.json").read_text())
    if run["dataset"] != fingerprint(folder) or run["engine"] != engine_id():
        raise ValueError("dataset or engine changed since tuning")
    return run


def compare(folder, out, *, redact_queries=False):
    run = load_run(folder, out)
    compare_run(folder, out, run, Recipe(**run["best"]), redact_queries=redact_queries)


def compare_run(folder, out, run, selected, *, redact_queries=False):
    docs = read_rows(folder / "corpus.jsonl")
    queries = read_rows(folder / "queries.jsonl")
    _, train_ids = judgments_with_ids(folder / "qrels/train.tsv", docs, queries)
    test, test_ids = judgments_with_ids(folder / "qrels/test.tsv", docs, queries)
    if not train_ids.isdisjoint(test_ids):
        raise ValueError("overlapping train and test query IDs")
    index = Index(docs)
    features = {q: index.prepare(queries[q]["text"]) for q in test}
    base = evaluate(index, features, test, Recipe())
    best = evaluate(index, features, test, selected)
    delta = np.array([best[q][0] - base[q][0] for q in test])
    rng = np.random.default_rng(run["seed"])
    bootstrap = [rng.choice(delta, size=len(delta)).mean() for _ in range(2000)]
    summary = dict(
        queries=len(test),
        wins=int((delta > 0).sum()),
        losses=int((delta < 0).sum()),
        delta=float(delta.mean()),
        interval=np.quantile(bootstrap, [0.025, 0.975]).tolist(),
    )
    for name, scores in [("baseline", base), ("selected", best)]:
        ndcg, recall = map(fmean, zip(*scores.values()))
        summary[name] = dict(ndcg=ndcg, recall=recall)
    print(json.dumps(summary, indent=2))
    rows = [dict(id=q, baseline=base[q][0], selected=best[q][0]) for q in test]
    save(
        out / "test.json",
        dict(
            dataset=run["dataset"],
            test_dataset=holdout_fingerprint(folder),
            summary=summary,
            recipe=run["best"],
            results=rows,
        ),
    )
    from .report import render

    render(out, run, summary, rows, queries, redact_queries=redact_queries)



