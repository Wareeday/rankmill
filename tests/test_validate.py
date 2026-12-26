import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


class ValidateCommandTests(unittest.TestCase):
    def _write_valid_dataset(self, root: Path) -> None:
        (root / "qrels").mkdir(parents=True, exist_ok=True)
        (root / "corpus.jsonl").write_text(
            json.dumps({"_id": "d1", "title": "Alpha", "text": "alpha beta"}) + "\n",
            encoding="utf-8",
        )
        (root / "queries.jsonl").write_text(
            json.dumps({"_id": "q1", "text": "alpha"}) + "\n"
            + json.dumps({"_id": "q2", "text": "beta"}) + "\n",
            encoding="utf-8",
        )
        (root / "qrels/train.tsv").write_text(
            "query-id\tcorpus-id\tscore\nq1\td1\t1\n", encoding="utf-8"
        )
        (root / "qrels/test.tsv").write_text(
            "query-id\tcorpus-id\tscore\nq2\td1\t1\n", encoding="utf-8"
        )

    def test_validate_succeeds_for_valid_dataset(self):
        with TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            self._write_valid_dataset(data)
            proc = subprocess.run(
                [sys.executable, "-m", "rankmill", "validate", str(data)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("Valid dataset", proc.stdout)
            self.assertIn("1 documents", proc.stdout)
            self.assertEqual(proc.stderr, "")

    def test_validate_warns_about_missing_and_blank_document_titles_only(self):
        with TemporaryDirectory() as tmp:
            data = Path(tmp)
            self._write_valid_dataset(data)
            corpus = data / "corpus.jsonl"
            with corpus.open("a", encoding="utf-8") as stream:
                for doc in [
                    {"_id": "missing"},
                    {"_id": "empty", "title": ""},
                    {"_id": "spaces", "title": " \t\u3000"},
                ]:
                    stream.write(json.dumps({**doc, "text": "example"}) + "\n")

            proc = subprocess.run(
                [sys.executable, "-m", "rankmill", "validate", str(data)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("4 documents", proc.stdout)
            self.assertEqual(
                proc.stderr.splitlines(),
                [
                    f"warning: {corpus}:{line} document {doc_id!r} has a blank or missing title"
                    for line, doc_id in enumerate(["missing", "empty", "spaces"], 2)
                ],
            )

    def test_validate_checks_surrogates_without_losing_other_row_errors(self):
        with TemporaryDirectory() as tmp:
            data = Path(tmp)
            self._write_valid_dataset(data)
            corpus = data / "corpus.jsonl"
            with corpus.open("a", encoding="utf-8") as stream:
                stream.write(r'{"_id":"d2","text":"\ud83d\ude80"}' + "\n")
            command = [sys.executable, "-m", "rankmill", "validate", str(data)]
            valid = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(valid.returncode, 0, valid.stderr)
            with corpus.open("a", encoding="utf-8") as stream:
                stream.write(r'{"_id":"d3","text":"bad\ud800"}' + "\n")
                stream.write("{not json\n")
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
            self.assertIn(f"{corpus}:3 row['text'] contains lone surrogate U+D800", result.stderr)
            self.assertIn(f"{corpus}:4 invalid JSON", result.stderr)
            self.assertEqual(result.stdout, "")

    def test_jsonl_uses_physical_line_numbers_with_unicode_separators(self):
        for separator in ("\u2028", "\u2029", "\u0085"):
            with self.subTest(separator=ascii(separator)), TemporaryDirectory() as tmp:
                data = Path(tmp)
                self._write_valid_dataset(data)
                corpus = data / "corpus.jsonl"
                first = json.dumps({"_id": "d1", "text": "left" + separator + "right"}, ensure_ascii=False)
                # Write CRLF bytes so both records are physical lines on every OS.
                corpus.write_bytes((first + "\r\n").encode("utf-8"))
                command = [sys.executable, "-m", "rankmill", "validate", str(data)]
                result = subprocess.run(command, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)

                second = first.replace('"d1"', '"d2"')[:-1] + r', "meta":{"tag":"\ud800"}}'
                corpus.write_bytes((first + "\r\n" + second + "\r\n").encode("utf-8"))
                result = subprocess.run(command, capture_output=True, text=True)
                self.assertEqual(result.returncode, 1)
                self.assertIn(f"{corpus}:2 row['meta']['tag'] contains lone surrogate U+D800", result.stderr)
                self.assertNotIn("invalid JSON", result.stderr)
                self.assertEqual(result.stdout, "")

    def test_validate_reports_all_problems_across_files_and_exits_nonzero(self):
        with TemporaryDirectory() as tmp:
            data = Path(tmp) / "bad"
            (data / "qrels").mkdir(parents=True)
            (data / "corpus.jsonl").write_text(
                json.dumps({"_id": "d1", "text": "ok"}) + "\n"
                + "{not json\n"
                + json.dumps({"_id": "d1", "text": "dup"}) + "\n",
                encoding="utf-8",
            )
            (data / "queries.jsonl").write_text(
                json.dumps({"_id": "q1", "text": "alpha"}) + "\n"
                + json.dumps({"_id": "q2"}) + "\n",
                encoding="utf-8",
            )
            (data / "qrels/train.tsv").write_text(
                "query-id\tcorpus-id\tscore\nq1\td1\t1\nq1\tmissing_doc\t1\nq1\td1\tnotanint\n",
                encoding="utf-8",
            )
            (data / "qrels/test.tsv").write_text(
                "query-id\tcorpus-id\tscore\nq1\td1\t0\n", encoding="utf-8"
            )
            proc = subprocess.run(
                [sys.executable, "-m", "rankmill", "validate", str(data)],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("corpus.jsonl:2 invalid JSON", proc.stderr)
            self.assertIn("corpus.jsonl:3 duplicate ID", proc.stderr)
            self.assertIn("queries.jsonl:2 missing required field(s): text", proc.stderr)
            self.assertIn("train.tsv:3 unknown corpus-id", proc.stderr)
            self.assertIn("train.tsv:4 score must be a whole number", proc.stderr)
            self.assertIn("test.tsv: no positive judgments", proc.stderr)
