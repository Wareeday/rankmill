"""Read BEIR-style datasets. Relevance labels stay outside the ranker."""

import csv
import hashlib
import json
import re
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
SHA256 = "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165"
FILES = ("corpus.jsonl", "queries.jsonl", "qrels/train.tsv", "qrels/test.tsv")
# Relevance grades are small in every public qrels (TREC uses 0-3); anything
# larger is a malformed row that would overflow nDCG's gain arithmetic later.
MAX_GRADE = 1_000_000
# SciFact's zip is ~2.7 MiB; cap streamed downloads so an unexpected response
# cannot exhaust memory or disk.
MAX_DOWNLOAD_BYTES = 20 * 1024 * 1024
DOWNLOAD_CHUNK_SIZE = 64 * 1024


def download(folder: Path):
    if folder.exists():
        if not folder.is_dir():
            raise ValueError(f"{folder} already exists and is not a directory")
        missing = [name for name in FILES if not (folder / name).is_file()]
        if missing:
            raise ValueError(f"{folder} is missing dataset files: {', '.join(missing)}")
        return
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent) as tmp:
        archive = Path(tmp) / "scifact.zip"
        digest = hashlib.sha256()
        total = 0
        with urlopen(URL, timeout=60) as response, archive.open("wb") as stream:
            headers = getattr(response, "headers", None)
            content_length = headers.get("Content-Length") if headers else None
            if content_length is not None:
                try:
                    declared = int(content_length)
                except ValueError:
                    declared = None
                if declared is not None and declared > MAX_DOWNLOAD_BYTES:
                    raise ValueError(
                        f"SciFact download exceeded size limit of {MAX_DOWNLOAD_BYTES} bytes"
                    )
            while chunk := response.read(DOWNLOAD_CHUNK_SIZE):
                total += len(chunk)
                if total > MAX_DOWNLOAD_BYTES:
                    raise ValueError(
                        f"SciFact download exceeded size limit of {MAX_DOWNLOAD_BYTES} bytes"
                    )
                stream.write(chunk)
                digest.update(chunk)
        if digest.hexdigest() != SHA256:
            raise ValueError("SciFact checksum mismatch")
        with ZipFile(archive) as source:
            for name in FILES:
                source.extract("scifact/" + name, tmp)
        (Path(tmp) / "scifact").rename(folder)


@contextmanager
def _open_dataset(path):
    try:
        with path.open(encoding="utf-8-sig") as stream:
            yield stream
    except UnicodeDecodeError:
        raise ValueError(f"{path}: dataset file is not valid UTF-8") from None


_SURROGATE = re.compile(r"[\ud800-\udfff]")


def _possible_surrogate(raw):
    # The input stream is strict UTF-8, so only a JSON escape can introduce one.
    return r"\ud" in raw or r"\uD" in raw


def _validate_strings(row, path, line):
    # The JSON decoder can accept deeper containers than Python recursion allows.
    pending = [("row", row)]
    while pending:
        field, value = pending.pop()
        if isinstance(value, str):
            match = _SURROGATE.search(value)
            if match:
                raise ValueError(
                    f"{path}:{line} {field} contains lone surrogate U+{ord(match[0]):04X}"
                )
        elif isinstance(value, dict):
            for key, child in value.items():
                location = f"{field}[{key!a}]"
                pending.append((location, child))
                pending.append((location, key))
        elif isinstance(value, list):
            pending.extend((f"{field}[{i}]", child) for i, child in enumerate(value))


def _parsed_row(raw, path, line):
    try:
        row = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}:{line} invalid JSON: {exc.msg}") from None
    if not isinstance(row, dict):
        raise ValueError(f"{path}:{line} expected JSON object")
    if _possible_surrogate(raw):
        _validate_strings(row, path, line)
    return row


def check_input_unicode(folder):
    """Check suspect records before opening a run's lock or checkpoint.

    Scan one line at a time: do not build a second corpus or parse ordinary
    records twice. Escaped backslashes and valid pairs are resolved by JSON.
    """
    for name in ("corpus.jsonl", "queries.jsonl"):
        path = folder / name
        with _open_dataset(path) as stream:
            for line, raw in enumerate(stream, 1):
                if _possible_surrogate(raw):
                    _parsed_row(raw, path, line)


def read_rows(path):
    rows = {}
    with _open_dataset(path) as stream:
        for line, raw in enumerate(stream, 1):
            if not raw.strip():
                # Blank lines are harmless in JSONL; the enumerate
                # keeps line numbers equal to the real file lines.
                continue
            row = _parsed_row(raw, path, line)
            missing = [field for field in ("_id", "text") if field not in row]
            if missing:
                fields = ", ".join(missing)
                raise ValueError(f"{path}:{line} missing required field(s): {fields}")
            raw_id = row["_id"]
            # A null or list ID would become "None" or "[1, 2]" and could
            # never match a qrels entry: reject early with the real line.
            if isinstance(raw_id, bool) or not isinstance(raw_id, (str, int)):
                raise ValueError(f"{path}:{line} _id must be a string or integer")
            if isinstance(raw_id, str):
                trimmed = raw_id.strip()
                if not trimmed:
                    raise ValueError(f"{path}:{line} _id must not be empty")
                if raw_id != trimmed:
                    raise ValueError(f"{path}:{line} _id must not have leading or trailing whitespace")
            key = str(raw_id)
            if (
                key in rows
                or not isinstance(row["text"], str)
                or not isinstance(row.get("title", ""), str)
            ):
                raise ValueError(f"{path}:{line} duplicate ID or invalid text")
            rows[key] = row
    if not rows:
        raise ValueError(f"empty file: {path}")
    return rows


def summarize(folder: Path) -> dict:
    """Counts of a loaded dataset: documents, queries and qrels per split."""
    counts = {
        "documents": len(read_rows(folder / "corpus.jsonl")),
        "queries": len(read_rows(folder / "queries.jsonl")),
    }
    for split in ("train", "test"):
        path = folder / "qrels" / f"{split}.tsv"
        rows = 0
        if path.exists():
            with path.open(encoding="utf-8-sig") as stream:
                rows = sum(1 for row in csv.DictReader(stream, delimiter="\t") if row.get("query-id"))
        counts[f"{split}_qrels"] = rows
    return counts


def judgments(path, docs, queries):
    labels, _ = judgments_with_ids(path, docs, queries)
    return labels


def judgments_with_ids(path, docs, queries):
    """Return positive labels and all query IDs, including zero-only queries."""
    labels = {}
    seen = {}
    with _open_dataset(path) as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        columns = reader.fieldnames or []
        seen_columns = set()
        for column in columns:
            if column in seen_columns:
                raise ValueError(f"{path}:{reader.line_num} duplicate qrels column {column!r}")
            seen_columns.add(column)
        missing = [
            column for column in ("query-id", "corpus-id", "score")
            if column not in seen_columns
        ]
        if missing:
            raise ValueError(
                f"{path}: qrels header is missing column(s): {', '.join(missing)}"
            )
        for row in reader:
            # DictReader skips blank lines, so reader.reader.line_num gives the real line.
            line = reader.reader.line_num
            if None in row:
                raise ValueError(f"{path}:{line} too many fields for the qrels header")
            q, d = row["query-id"], row["corpus-id"]
            for column, value in (("query-id", q), ("corpus-id", d)):
                if value is not None and value != value.strip():
                    raise ValueError(
                        f"{path}:{line} {column} must not have leading or trailing whitespace"
                    )
            try:
                grade = int(row["score"])
            except (TypeError, ValueError):
                raise ValueError(
                    f"{path}:{line} score must be a whole number, "
                    f"got {row['score']!r}"
                ) from None
            if grade > MAX_GRADE:
                raise ValueError(
                    f"{path}:{line} score {grade} exceeds the maximum "
                    f"supported grade {MAX_GRADE}"
                )
            if q not in queries or d not in docs or grade < 0:
                raise ValueError(
                    f"{path}:{line} invalid judgment {q}, {d} "
                    "(unknown query or document, or a negative grade)"
                )
            previous = seen.setdefault((q, d), grade)
            if previous != grade:
                raise ValueError(
                    f"{path}:{line} conflicting judgments for "
                    f"{q}, {d}: {previous} and {grade}"
                )
            if grade:
                labels.setdefault(q, {})[d] = grade
    if not labels:
        raise ValueError(f"no positive judgments in {path}")
    return labels, {q for q, _ in seen}


def _fingerprint(folder, names):
    digest = hashlib.sha256()
    for name in names:
        file_digest = hashlib.sha256()
        with (folder / name).open("rb") as stream:
            for chunk in iter(lambda: stream.read(64 * 1024), b""):
                file_digest.update(chunk)
        digest.update(file_digest.digest())
    return digest.hexdigest()


def fingerprint(folder):
    return _fingerprint(folder, FILES[:3])


def holdout_fingerprint(folder):
    return _fingerprint(folder, FILES)
