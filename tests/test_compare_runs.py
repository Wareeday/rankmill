import csv
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from rankmill.compare_runs import compare_test_runs


def _write_test_json(path: Path, rows: list[dict]) -> Path:
    path.write_text(
        json.dumps({"summary": {"queries": len(rows)}, "results": rows}),
        encoding="utf-8",
    )
    return path


class CompareTestRunsTests(unittest.TestCase):
    def test_reordered_rows_match_by_query_id(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = _write_test_json(
                root / "a.json",
                [
                    {"id": "q1", "baseline": 0.5, "selected": 0.6},
                    {"id": "q2", "baseline": 0.4, "selected": 0.8},
                    {"id": "q3", "baseline": 0.7, "selected": 0.7},
                ],
            )
            second = _write_test_json(
                root / "b.json",
                [
                    {"id": "q3", "baseline": 0.7, "selected": 0.7},
                    {"id": "q1", "baseline": 0.5, "selected": 0.9},
                    {"id": "q2", "baseline": 0.4, "selected": 0.5},
                ],
            )
            summary = compare_test_runs(first, second)
            self.assertEqual(summary["queries"], 3)
            self.assertEqual(summary["wins"], 1)
            self.assertEqual(summary["losses"], 1)
            self.assertEqual(summary["ties"], 1)
            self.assertAlmostEqual(summary["delta"], 0.0, places=9)
            self.assertAlmostEqual(summary["first_ndcg"], 0.7, places=9)
            self.assertAlmostEqual(summary["second_ndcg"], 0.7, places=9)

    def test_rejects_mismatched_query_sets(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = _write_test_json(
                root / "a.json",
                [{"id": "q1", "selected": 0.5}, {"id": "q2", "selected": 0.6}],
            )
            second = _write_test_json(
                root / "b.json",
                [{"id": "q1", "selected": 0.5}, {"id": "q3", "selected": 0.6}],
            )
            with self.assertRaisesRegex(ValueError, "mismatched query sets"):
                compare_test_runs(first, second)

    def test_rejects_missing_and_duplicate_query_ids(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            valid = _write_test_json(root / "valid.json", [{"id": "q1", "selected": 0.5}])
            missing = _write_test_json(root / "missing.json", [{"selected": 0.5}])
            dup = _write_test_json(
                root / "dup.json",
                [{"id": "q1", "selected": 0.5}, {"id": "q1", "selected": 0.7}],
            )
            with self.assertRaisesRegex(ValueError, "missing a query id"):
                compare_test_runs(missing, valid)
            with self.assertRaisesRegex(ValueError, "duplicate query id"):
                compare_test_runs(valid, dup)

    def test_rejects_out_of_range_selected_scores(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            valid = _write_test_json(root / "valid.json", [{"id": "q1", "selected": 0.5}])
            high = _write_test_json(root / "high.json", [{"id": "q1", "selected": 2.0}])
            low = _write_test_json(root / "low.json", [{"id": "q1", "selected": -1.0}])
            with self.assertRaisesRegex(ValueError, r"high\.json: result row 1 .*outside \[0, 1\]"):
                compare_test_runs(valid, high)
            with self.assertRaisesRegex(ValueError, r"low\.json: result row 1 .*outside \[0, 1\]"):
                compare_test_runs(low, valid)

    def test_accepts_boundary_selected_scores(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = _write_test_json(
                root / "a.json",
                [{"id": "q1", "selected": 0}, {"id": "q2", "selected": 1.0}],
            )
            second = _write_test_json(
                root / "b.json",
                [{"id": "q1", "selected": 1}, {"id": "q2", "selected": 1.0}],
            )
            summary = compare_test_runs(first, second)
            self.assertEqual(summary["queries"], 2)
            self.assertEqual(summary["wins"], 1)
            self.assertEqual(summary["losses"], 0)
            self.assertEqual(summary["ties"], 1)
            self.assertAlmostEqual(summary["delta"], 0.5, places=9)

    def _write_with_metadata(self, path: Path, metadata: dict) -> Path:
        rows = [{"id": "q1", "selected": 0.5}, {"id": "q2", "selected": 0.6}]
        path.write_text(
            json.dumps({**metadata, "summary": {"queries": len(rows)}, "results": rows}),
            encoding="utf-8",
        )
        return path

    def test_accepts_matching_dataset_metadata(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta = {"dataset": "train-a", "test_dataset": "test-a"}
            first = self._write_with_metadata(root / "a.json", meta)
            second = self._write_with_metadata(root / "b.json", meta)
            self.assertEqual(compare_test_runs(first, second)["queries"], 2)

    def test_rejects_runs_from_different_datasets(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = self._write_with_metadata(
                root / "a.json", {"dataset": "train-a", "test_dataset": "test-a"}
            )
            other_train = self._write_with_metadata(
                root / "b.json", {"dataset": "train-b", "test_dataset": "test-a"}
            )
            other_test = self._write_with_metadata(
                root / "c.json", {"dataset": "train-a", "test_dataset": "test-b"}
            )
            with self.assertRaisesRegex(ValueError, "mismatched dataset:"):
                compare_test_runs(first, other_train)
            with self.assertRaisesRegex(ValueError, "mismatched test_dataset:"):
                compare_test_runs(first, other_test)

    def test_missing_dataset_metadata_is_compared_by_query_id(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = self._write_with_metadata(root / "old.json", {})
            new = self._write_with_metadata(
                root / "new.json", {"dataset": "train-a", "test_dataset": "test-a"}
            )
            self.assertEqual(compare_test_runs(old, new)["queries"], 2)
            self.assertEqual(compare_test_runs(old, old)["queries"], 2)

    def test_cli_csv_pairs_queries_in_first_run_order(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = _write_test_json(root / "a.json", [
                {"id": "q,2", "selected": 0.75}, {"id": "q1", "selected": 0.25},
            ])
            second = _write_test_json(root / "b.json", [
                {"id": "q1", "selected": 0.5}, {"id": "q,2", "selected": 0.25},
            ])
            output = root / "scores.csv"
            proc = subprocess.run(
                [sys.executable, "-m", "rankmill", "compare", str(first), str(second),
                 "--csv", str(output)],
                capture_output=True, text=True, check=True,
            )
            self.assertEqual(json.loads(proc.stdout)["queries"], 2)
            with output.open(encoding="utf-8", newline="") as stream:
                self.assertEqual(list(csv.reader(stream)), [
                    ["query_id", "first_ndcg", "second_ndcg", "delta"],
                    ["q,2", "0.75", "0.25", "-0.5"],
                    ["q1", "0.25", "0.5", "0.25"],
                ])
            with self.assertRaises(FileExistsError):
                compare_test_runs(first, second, csv_path=first)

    def test_cli_compare_outputs_json_summary(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = _write_test_json(
                root / "a.json",
                [{"id": "q1", "selected": 0.2}, {"id": "q2", "selected": 0.8}],
            )
            second = _write_test_json(
                root / "b.json",
                [{"id": "q2", "selected": 0.8}, {"id": "q1", "selected": 0.6}],
            )
            proc = subprocess.run(
                [sys.executable, "-m", "rankmill", "compare", str(first), str(second)],
                capture_output=True,
                text=True,
                check=True,
            )
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["queries"], 2)
            self.assertEqual(payload["wins"], 1)
            self.assertEqual(payload["losses"], 0)
            self.assertEqual(payload["ties"], 1)
            self.assertAlmostEqual(payload["delta"], 0.2, places=9)
