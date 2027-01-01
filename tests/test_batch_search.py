import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


class BatchSearchTests(unittest.TestCase):
    def _build_dataset_and_tune(self, root: Path) -> tuple[Path, Path]:
        data = root / "data"
        (data / "qrels").mkdir(parents=True)
        (data / "corpus.jsonl").write_text(
            json.dumps({"_id": "d1", "title": "Alpha Doc", "text": "alpha beta"}) + "\n"
            + json.dumps({"_id": "d2", "title": "Gamma Doc", "text": "gamma delta"}) + "\n",
            encoding="utf-8",
        )
        (data / "queries.jsonl").write_text(
            json.dumps({"_id": "q1", "text": "alpha"}) + "\n"
            + json.dumps({"_id": "q2", "text": "gamma"}) + "\n",
            encoding="utf-8",
        )
        (data / "qrels/train.tsv").write_text("query-id\tcorpus-id\tscore\nq1\td1\t1\n", encoding="utf-8")
        (data / "qrels/test.tsv").write_text("query-id\tcorpus-id\tscore\nq2\td2\t1\n", encoding="utf-8")
        out = root / "run"
        subprocess.run(
            [sys.executable, "-m", "rankmill", "tune", str(data), "--trials", "1", "--seed", "42", "--out", str(out)],
            check=True,
            capture_output=True,
            text=True,
        )
        return data, out

    def test_batch_search_groups_results_in_order_and_continues_after_no_match(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, out = self._build_dataset_and_tune(root)
            queries_file = root / "queries.txt"
            queries_file.write_text("alpha\nnonexistentterm\ngamma\n", encoding="utf-8")

            text_proc = subprocess.run(
                [sys.executable, "-m", "rankmill", "search", str(data), "--out", str(out), "--queries-file", str(queries_file)],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn('Query: "alpha"', text_proc.stdout)
            self.assertIn("d1\tAlpha Doc", text_proc.stdout)
            self.assertIn('No matching documents for query "nonexistentterm"', text_proc.stdout)
            self.assertIn('Query: "gamma"', text_proc.stdout)
            self.assertIn("d2\tGamma Doc", text_proc.stdout)
            self.assertLess(text_proc.stdout.index('Query: "alpha"'), text_proc.stdout.index('Query: "nonexistentterm"'))
            self.assertLess(text_proc.stdout.index('Query: "nonexistentterm"'), text_proc.stdout.index('Query: "gamma"'))

            jsonl_proc = subprocess.run(
                [sys.executable, "-m", "rankmill", "search", str(data), "--out", str(out), "--queries-file", str(queries_file), "--jsonl"],
                check=True,
                capture_output=True,
                text=True,
            )
            records = [json.loads(line) for line in jsonl_proc.stdout.splitlines()]
            self.assertEqual([r["query"] for r in records], ["alpha", "nonexistentterm", "gamma"])
            self.assertEqual([r["id"] for r in records[0]["results"]], ["d1"])
            self.assertEqual(records[1]["results"], [])
            self.assertEqual([r["id"] for r in records[2]["results"]], ["d2"])
