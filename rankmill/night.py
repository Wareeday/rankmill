"""Resumable, time-bounded program search."""

import hashlib
import json
import math
import sqlite3
from collections import OrderedDict
from contextlib import closing, suppress
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean
from time import monotonic

from ._night_compat import (
    BOUNDED_CACHE_ENGINE,
    LEGACY_DEFAULT_ENGINE,
    PRE_DATA_HASH_ENGINE,
    PRE_PROGRESS_ENGINE,
    PRE_RECALL_FIX_ENGINE,
    PRE_STATE_ENGINE,
    PRE_STREAM_ENGINE,
    PRE_SURROGATE_ENGINE,
    PROGRESS_ENGINE,
    STATE_ENGINE,
    TUNE_FALLBACK_ENGINE,
)
from .data import check_input_unicode, fingerprint, judgments, read_rows
from .experiment import compare_run, engine_id, evaluate, save
from .formulas import CHOICES, compile_score, propose, remaining, source
from .ranking import Index


class BoundedQueryFeatures:
    """Cache matching queries in LRU order within entry and byte limits."""

    def __init__(self, index, queries, *, max_bytes=8 * 1024 * 1024, max_entries=256):
        self.index = index
        self.queries = queries
        self.max_bytes = max_bytes
        self.max_entries = max_entries
        self.values = OrderedDict()
        self.bytes = 0

    def __getitem__(self, query):
        if query in self.values:
            self.values.move_to_end(query)
            return self.values[query]
        prepared = self.index.prepare(self.queries[query]["text"])
        if prepared is None:
            return None
        size = self._size(prepared)
        if self.max_entries <= 0 or size > self.max_bytes:
            return prepared
        while len(self.values) >= self.max_entries or self.bytes + size > self.max_bytes:
            _, oldest = self.values.popitem(last=False)
            self.bytes -= self._size(oldest)
        self.values[query] = prepared
        self.bytes += size
        return prepared

    @staticmethod
    def _size(prepared):
        return sum(array.nbytes for array in prepared[:-1]) if prepared else 0


def _checkpoint_file(db):
    for _, name, filename in db.execute("PRAGMA database_list"):
        if name == "main" and filename:
            return filename
    return "night.sqlite"


def _checkpoint_json(text, where):
    try:
        return json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(
            f"corrupted checkpoint {where}: invalid JSON ({error.msg})"
        ) from None


def checkpoint(db, folder, seed, *, low_memory=False):
    digest = hashlib.sha256(engine_id().encode())
    for name in ("night.py", "formulas.py", "data.py"):
        digest.update(Path(__file__).with_name(name).read_bytes())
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
    path = _checkpoint_file(db)
    if existing:
        saved = _checkpoint_json(existing[0], f"{path}: metadata")
        if not isinstance(saved, dict):
            raise ValueError(
                f"corrupted checkpoint {path}: metadata is not a JSON object"
            )
        # Overnight proposes formulas, not the recipes changed by tune's fallback.
        compatible = meta["engine"] == TUNE_FALLBACK_ENGINE and (
            saved == {**meta, "engine": BOUNDED_CACHE_ENGINE}
            or (not low_memory and saved == {**meta, "engine": LEGACY_DEFAULT_ENGINE})
        )
        same_search = (
            meta["engine"] == PROGRESS_ENGINE
            and (
                saved == {**meta, "engine": PRE_PROGRESS_ENGINE}
                or saved == {**meta, "engine": PRE_SURROGATE_ENGINE}
                or saved == {**meta, "engine": PRE_DATA_HASH_ENGINE}
                or saved == {**meta, "engine": PRE_RECALL_FIX_ENGINE}
                or saved == {**meta, "engine": PRE_STREAM_ENGINE}
            )
        )
        same_trials = (
            meta["engine"] == STATE_ENGINE
            and saved == {**meta, "engine": PRE_STATE_ENGINE}
        )
        if saved != meta and not compatible and not same_search and not same_trials:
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
    rows = []
    for trial, result in db.execute(
        "SELECT trial, result FROM trials ORDER BY trial"
    ):
        where = f"{path}: trial {trial}"
        row = _checkpoint_json(result, where)
        if not isinstance(row, dict):
            raise ValueError(f"corrupted checkpoint {where}: result is not a JSON object")
        recipe = row.get("recipe")
        if not isinstance(recipe, dict):
            raise ValueError(
                f"corrupted checkpoint {where}: recipe is missing or not a JSON object"
            )
        missing = [key for key in CHOICES if key not in recipe]
        if missing:
            raise ValueError(
                f"corrupted checkpoint {where}: genome is missing "
                f"field(s) {', '.join(missing)}"
            )
        ndcg = row.get("ndcg")
        if (
            isinstance(ndcg, bool)
            or not isinstance(ndcg, (int, float))
            or not math.isfinite(ndcg)
        ):
            raise ValueError(
                f"corrupted checkpoint {where}: ndcg is missing or not a finite number"
            )
        rows.append(row)
    return {**meta, "trials": rows}


def genome(row):
    return tuple(row["recipe"][key] for key in CHOICES)


def evolve(folder, db, run, hours, limit, *, low_memory=False, on_progress=None):
    rows = run["trials"]
    leader = max(rows, key=lambda row: row["ndcg"], default=None)
    if on_progress is not None and leader is not None:
        on_progress(len(rows), leader)
    docs = read_rows(folder / "corpus.jsonl")
    queries = read_rows(folder / "queries.jsonl")
    labels = judgments(folder / "qrels/train.tsv", docs, queries)
    index = Index(docs)
    features = (BoundedQueryFeatures(index, queries) if low_memory else
                {q: index.prepare(queries[q]["text"]) for q in labels})
    seen = {genome(row) for row in rows}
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
        if on_progress is not None:
            on_progress(len(rows), leader)
        print(
            f"{len(rows):5} {'keep' if keep else 'skip'}  nDCG {ndcg:.5f}  recall {recall:.5f}  {candidate}",
            flush=True,
        )
    return leader


def overnight(folder, out, hours, limit, seed, *, low_memory=False, redact_queries=False):
    if (
        not math.isfinite(hours)
        or hours <= 0
        or seed < 0
        or (limit is not None and limit < 1)
    ):
        raise ValueError("hours and trials must be positive, seed must be nonnegative")
    if not (folder / "qrels/test.tsv").is_file():
        raise ValueError("missing qrels/test.tsv for final evaluation")
    check_input_unicode(folder)
    out.mkdir(exist_ok=True, parents=True)
    if (out / "run.json").exists():
        raise ValueError("use a separate output directory for overnight")

    snapshot = {"completed_trials": 0}

    def write_snapshot(state):
        save(out / "progress.json", {
            **snapshot,
            "state": state,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        })

    def publish_progress(completed, best):
        snapshot.update({
            "completed_trials": completed,
            "best_trial": best["trial"],
            "training_ndcg_at_10": best["ndcg"],
            "training_recall_at_10": best["recall"],
        })
        write_snapshot("running")

    try:
        with closing(sqlite3.connect(out / "night.sqlite", timeout=0)) as db:
            run = checkpoint(db, folder, seed, low_memory=low_memory)
            try:
                leader = evolve(
                    folder, db, run, hours, limit, low_memory=low_memory,
                    on_progress=publish_progress,
                )
                run["best"] = leader["recipe"]
                run["source"] = source(genome(leader))
                save(out / "history.json", run)
                temp = out / "best.py.tmp"
                temp.write_text(run["source"], encoding="utf-8")
                temp.replace(out / "best.py")
                print(
                    f"Selected trial {leader['trial']} of {len(run['trials'])}: {out / 'best.py'}"
                )
                compare_run(
                    folder,
                    out,
                    run,
                    compile_score(genome(leader)),
                    redact_queries=redact_queries,
                )
                write_snapshot("finished")
            except (Exception, KeyboardInterrupt):
                # Keep the original failure if the snapshot cannot be written.
                with suppress(OSError, ValueError):
                    write_snapshot("failed")
                raise
    except sqlite3.Error as error:
        raise ValueError(f"cannot access checkpoint in {out}: {error}") from error
