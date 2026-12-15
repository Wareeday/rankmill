"""Resumable, time-bounded program search."""

import hashlib
import json
import inspect
import math
import sqlite3
from contextlib import closing
from pathlib import Path
from statistics import fmean
from time import monotonic

from .data import fingerprint, judgments, read_rows
from .experiment import compare_run, engine_id, evaluate, save
from .formulas import CHOICES, compile_score, propose, remaining, source
from .ranking import Index


# Exact upstream checkpoint format on 0b2d67a. Default search and trial
# serialization are unchanged by the opt-in cache. Remove this bridge if
# default overnight search semantics or its checkpoint format changes.
LEGACY_DEFAULT_ENGINE = "8dc33bf3be9146f76bd850cffd3427090ae084bae68114f1bac95b45de94cb81"
# Rejecting conflicting judgments leaves labels unchanged for all accepted data.
LEGACY_DEFAULT_COMPANIONS = "140342cc2d80830bb37f2d8aaf08afecfc9989749b9df760d4fc69923d854fcc"
LEGACY_DEFAULT_EVOLVE = "57018e3aff837f1ef80189ee1ec06b9d4836dccc766ca6dbac1ea6e22af88b7b"


class BoundedQueryFeatures:
    """Keep a fixed budget of prepared query features; recompute the rest."""

    def __init__(self, index, queries, *, max_bytes=8 * 1024 * 1024, max_entries=256):
        self.index = index
        self.queries = queries
        self.max_bytes = max_bytes
        self.max_entries = max_entries
        self.values = {}
        self.bytes = 0

    def __getitem__(self, query):
        if query in self.values:
            return self.values[query]
        prepared = self.index.prepare(self.queries[query]["text"])
        size = sum(array.nbytes for array in prepared[:-1]) if prepared else 0
        if len(self.values) < self.max_entries and size <= self.max_bytes - self.bytes:
            self.values[query] = prepared
            self.bytes += size
        return prepared


def checkpoint(db, folder, seed, *, low_memory=False):
    engine = engine_id().encode()
    digest = hashlib.sha256(engine)
    companion_digest = hashlib.sha256(engine)
    for name in ("night.py", "formulas.py", "data.py"):
        body = Path(__file__).with_name(name).read_bytes()
        digest.update(body)
        if name != "night.py":
            companion_digest.update(body)
    meta = dict(dataset=fingerprint(folder), seed=seed, engine=digest.hexdigest())
    if low_memory:
        meta["feature_cache"] = "bounded-v1"
    db.execute("PRAGMA locking_mode=EXCLUSIVE")
    db.execute("BEGIN EXCLUSIVE")
    db.execute("CREATE TABLE IF NOT EXISTS settings (metadata TEXT)")
    db.execute(
        "CREATE TABLE IF NOT EXISTS trials (trial INTEGER PRIMARY KEY, result TEXT)"
    )
    existing = db.execute("SELECT metadata FROM settings").fetchone()
    if existing:
        saved = json.loads(existing[0])
        legacy_default = (
            not low_memory
            and companion_digest.hexdigest() == LEGACY_DEFAULT_COMPANIONS
            and saved == {**meta, "engine": LEGACY_DEFAULT_ENGINE}
            and hashlib.sha256(inspect.getsource(evolve).rstrip().encode()).hexdigest()
            == LEGACY_DEFAULT_EVOLVE
        )
        if saved != meta and not legacy_default:
            raise ValueError(
                "dataset, engine or seed changed, or feature cache mode differs; "
                "use a fresh output directory"
            )
        # Preserve legacy metadata when resuming; the original version can
        # still read the same database. Do not rewrite it to a new engine ID.
        meta = saved
    else:
        db.execute("INSERT INTO settings VALUES (?)", (json.dumps(meta),))
    db.commit()
    rows = [
        json.loads(row[0])
        for row in db.execute("SELECT result FROM trials ORDER BY trial")
    ]
    return {**meta, "trials": rows}


def genome(row):
    return tuple(row["recipe"][key] for key in CHOICES)


def evolve(folder, db, run, hours, limit, *, low_memory=False):
    docs = read_rows(folder / "corpus.jsonl")
    queries = read_rows(folder / "queries.jsonl")
    labels = judgments(folder / "qrels/train.tsv", docs, queries)
    index = Index(docs)
    features = (BoundedQueryFeatures(index, queries) if low_memory else
                {q: index.prepare(queries[q]["text"]) for q in labels})
    rows = run["trials"]
    seen = {genome(row) for row in rows}
    leader = max(rows, key=lambda row: row["ndcg"], default=None)
    fallback = remaining(seen)
    end = monotonic() + hours * 3600
    while (limit is None or len(rows) < limit) and (not rows or monotonic() < end):
        candidate = propose(genome(leader) if leader else None, seen, run["seed"])
        if candidate is None:
            candidate = next(fallback, None)
            if candidate is None:
                print("All formulas evaluated.")
                break
        start = monotonic()
        results = evaluate(index, features, labels, compile_score(candidate))
        ndcg, recall = map(fmean, zip(*results.values()))
        keep = leader is None or ndcg > leader["ndcg"]
        row = dict(
            trial=len(rows) + 1,
            recipe=dict(zip(CHOICES, candidate)),
            ndcg=ndcg,
            recall=recall,
            seconds=round(monotonic() - start, 4),
            kept=keep,
        )
        with db:
            db.execute(
                "INSERT INTO trials VALUES (?,?)", (row["trial"], json.dumps(row))
            )
        rows.append(row)
        seen.add(candidate)
        if keep:
            leader = row
        print(
            f"{len(rows):5} {'keep' if keep else 'skip'}  nDCG {ndcg:.5f}  recall {recall:.5f}  {candidate}",
            flush=True,
        )
    return leader


def overnight(folder, out, hours, limit, seed, *, low_memory=False):
    if (
        not math.isfinite(hours)
        or hours <= 0
        or seed < 0
        or (limit is not None and limit < 1)
    ):
        raise ValueError("hours and trials must be positive, seed must be nonnegative")
    if not (folder / "qrels/test.tsv").is_file():
        raise ValueError("missing qrels/test.tsv for final evaluation")
    out.mkdir(exist_ok=True, parents=True)
    if (out / "run.json").exists():
        raise ValueError("use a separate output directory for overnight")
    try:
        with closing(sqlite3.connect(out / "night.sqlite", timeout=0)) as db:
            run = checkpoint(db, folder, seed, low_memory=low_memory)
            leader = evolve(folder, db, run, hours, limit, low_memory=low_memory)
            run["best"] = leader["recipe"]
            run["source"] = source(genome(leader))
            save(out / "history.json", run)
            temp = out / "best.py.tmp"
            temp.write_text(run["source"], encoding="utf-8")
            temp.replace(out / "best.py")
            print(
                f"Selected trial {leader['trial']} of {len(run['trials'])}: {out / 'best.py'}"
            )
            compare_run(folder, out, run, compile_score(genome(leader)))
    except sqlite3.Error as error:
        raise ValueError(f"cannot access checkpoint in {out}: {error}") from error
