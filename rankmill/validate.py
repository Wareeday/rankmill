"""Pre-flight validation for BEIR-style datasets, collecting all problems in one pass."""

import csv
import json
from pathlib import Path

from .data import MAX_GRADE


def _validate_jsonl(path: Path, problems: list[str]) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    if not path.exists():
        problems.append(f"{path}: missing required dataset file")
        return rows
    try:
        raw_text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        problems.append(f"{path}: dataset file is not valid UTF-8")
        return rows
    except OSError as exc:
        problems.append(f"{path}: could not read file ({exc})")
        return rows

    for line, raw in enumerate(raw_text.splitlines(), 1):
        if not raw.strip():
            continue
        try:
            row = json.loads(raw)
        except json.JSONDecodeError as exc:
            problems.append(f"{path}:{line} invalid JSON: {exc.msg}")
            continue
        if not isinstance(row, dict):
            problems.append(f"{path}:{line} expected JSON object")
            continue
        missing = [field for field in ("_id", "text") if field not in row]
        if missing:
            problems.append(f"{path}:{line} missing required field(s): {', '.join(missing)}")
            continue
        raw_id = row["_id"]
        if isinstance(raw_id, bool) or not isinstance(raw_id, (str, int)):
            problems.append(f"{path}:{line} _id must be a string or integer")
            continue
        if isinstance(raw_id, str):
            trimmed = raw_id.strip()
            if not trimmed:
                problems.append(f"{path}:{line} _id must not be empty")
                continue
            if raw_id != trimmed:
                problems.append(f"{path}:{line} _id must not have leading or trailing whitespace")
                continue
        key = str(raw_id)
        if key in rows:
            problems.append(f"{path}:{line} duplicate ID {key!r}")
            continue
        if not isinstance(row["text"], str):
            problems.append(f"{path}:{line} text must be a string")
            continue
        if not isinstance(row.get("title", ""), str):
            problems.append(f"{path}:{line} title must be a string")
            continue
        rows[key] = row

    if not rows:
        problems.append(f"{path}: empty file (no valid records)")
    return rows


def _validate_qrels(
    path: Path,
    docs: dict[str, dict],
    queries: dict[str, dict],
    problems: list[str],
) -> int:
    if not path.exists():
        problems.append(f"{path}: missing required qrels file")
        return 0
    try:
        raw_text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        problems.append(f"{path}: dataset file is not valid UTF-8")
        return 0
    except OSError as exc:
        problems.append(f"{path}: could not read file ({exc})")
        return 0

    reader = csv.DictReader(raw_text.splitlines(), delimiter="\t")
    columns = reader.fieldnames or []
    seen_columns: set[str] = set()
    for column in columns:
        if column in seen_columns:
            problems.append(f"{path}:{reader.line_num} duplicate qrels column {column!r}")
        seen_columns.add(column)
    missing = [c for c in ("query-id", "corpus-id", "score") if c not in seen_columns]
    if missing:
        problems.append(f"{path}: qrels header is missing column(s): {', '.join(missing)}")
        return 0

    seen: dict[tuple[str, str], int] = {}
    positive = 0
    for row in reader:
        line = reader.reader.line_num
        if None in row:
            problems.append(f"{path}:{line} too many fields for the qrels header")
            continue
        q, d = row["query-id"], row["corpus-id"]
        bad_ws = False
        for column, value in (("query-id", q), ("corpus-id", d)):
            if value is not None and value != value.strip():
                problems.append(
                    f"{path}:{line} {column} must not have leading or trailing whitespace"
                )
                bad_ws = True
        if bad_ws:
            continue
        try:
            grade = int(row["score"])
        except (TypeError, ValueError):
            problems.append(
                f"{path}:{line} score must be a whole number, got {row['score']!r}"
            )
            continue
        if grade > MAX_GRADE:
            problems.append(
                f"{path}:{line} score {grade} exceeds the maximum supported grade {MAX_GRADE}"
            )
            continue
        if grade < 0:
            problems.append(f"{path}:{line} invalid negative grade {grade} for {q}, {d}")
            continue
        if queries and q not in queries:
            problems.append(f"{path}:{line} unknown query-id {q!r}")
            continue
        if docs and d not in docs:
            problems.append(f"{path}:{line} unknown corpus-id {d!r}")
            continue
        previous = seen.setdefault((q, d), grade)
        if previous != grade:
            problems.append(
                f"{path}:{line} conflicting judgments for {q}, {d}: {previous} and {grade}"
            )
            continue
        if grade > 0:
            positive += 1

    if positive == 0:
        problems.append(f"{path}: no positive judgments")
    return positive


def validate_dataset(folder: Path) -> tuple[list[str], dict[str, int]]:
    """Validate corpus, queries, and train/test qrels, returning all problems found."""
    problems: list[str] = []
    docs = _validate_jsonl(folder / "corpus.jsonl", problems)
    queries = _validate_jsonl(folder / "queries.jsonl", problems)
    train_pos = _validate_qrels(folder / "qrels/train.tsv", docs, queries, problems)
    test_pos = _validate_qrels(folder / "qrels/test.tsv", docs, queries, problems)
    stats = {
        "documents": len(docs),
        "queries": len(queries),
        "train_judgments": train_pos,
        "test_judgments": test_pos,
    }
    return problems, stats
