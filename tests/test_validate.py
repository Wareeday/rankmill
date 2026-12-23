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
