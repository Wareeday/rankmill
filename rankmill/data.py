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
            row = json.loads(raw)
            key = str(row["_id"])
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


def judgments(path, docs, queries):
    labels = {}
    seen = {}
    with path.open(encoding="utf-8-sig") as stream:
        rows = csv.DictReader(stream, delimiter="\t")
        for row in rows:
            q, d = row["query-id"], row["corpus-id"]
            grade = int(row["score"])
            if q not in queries or d not in docs or grade < 0:
                raise ValueError(f"invalid judgment {q}, {d} in {path}")
            previous = seen.setdefault((q, d), grade)
            if previous != grade:
                # DictReader.line_num can lag behind when it skips blank lines.
                raise ValueError(
                    f"{path}:{rows.reader.line_num} conflicting judgments for "
                    f"{q}, {d}: {previous} and {grade}"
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
