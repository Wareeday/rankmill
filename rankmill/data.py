"""Read BEIR-style datasets. Relevance labels stay outside the ranker."""

import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
SHA256 = "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165"
FILES = ("corpus.jsonl", "queries.jsonl", "qrels/train.tsv", "qrels/test.tsv")


def download(folder: Path):
    if folder.exists():
        raise ValueError(f"{folder} already exists")
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent) as tmp:
        archive = Path(tmp) / "scifact.zip"
        with urlopen(URL, timeout=60) as response:
            archive.write_bytes(response.read())
        if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
            raise ValueError("SciFact checksum mismatch")
        with ZipFile(archive) as source:
            for name in FILES:
                source.extract("scifact/" + name, tmp)
        (Path(tmp) / "scifact").rename(folder)


def read_rows(path):
    rows = {}
    with path.open(encoding="utf-8-sig") as stream:
        for line, raw in enumerate(stream, 1):
            try:
                row = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line} invalid JSON: {exc.msg}") from None
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line} expected JSON object")
            missing = [field for field in ("_id", "text") if field not in row]
            if missing:
                fields = ", ".join(missing)
                raise ValueError(f"{path}:{line} missing required field(s): {fields}")
            raw_id = row["_id"]
            # A null or list ID would become "None" or "[1, 2]" and could
            # never match a qrels entry: reject early with the real line.
            if isinstance(raw_id, bool) or not isinstance(raw_id, (str, int)):
                raise ValueError(f"{path}:{line} _id must be a string or integer")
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
    labels = {}
    with path.open(encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        missing = [
            column for column in ("query-id", "corpus-id", "score")
            if column not in (reader.fieldnames or [])
        ]
        if missing:
            raise ValueError(
                f"{path}: qrels header is missing column(s): {', '.join(missing)}"
            )
        for line, row in enumerate(reader, 2):
            q, d = row["query-id"], row["corpus-id"]
            try:
                grade = int(row["score"])
            except ValueError:
                raise ValueError(
                    f"{path}:{line} score must be a whole number, "
                    f"got {row['score']!r}"
                ) from None
            if q not in queries or d not in docs or grade < 0:
                raise ValueError(
                    f"{path}:{line} invalid judgment {q}, {d} "
                    "(unknown query or document, or a negative grade)"
                )
            if grade:
                labels.setdefault(q, {})[d] = grade
    if not labels:
        raise ValueError(f"no positive judgments in {path}")
    return labels


def fingerprint(folder):
    digest = hashlib.sha256()
    for name in FILES[:3]:
        digest.update(hashlib.sha256((folder / name).read_bytes()).digest())
    return digest.hexdigest()


def holdout_fingerprint(folder):
    digest = hashlib.sha256()
    for name in FILES:
        digest.update(hashlib.sha256((folder / name).read_bytes()).digest())
    return digest.hexdigest()
