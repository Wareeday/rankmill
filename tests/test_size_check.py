import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from rankmill.__main__ import main


class SizeCheckTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "qrels").mkdir()
        (self.root / "corpus.jsonl").write_text(json.dumps({"_id": "0", "text": "red"}))
        (self.root / "queries.jsonl").write_text(
            "\n".join(json.dumps({"_id": str(i), "text": "red"}) for i in range(4))
        )

    def tune(self, queries, trials, *args):
        # The last query has only a zero grade, so tuning does not use it.
        rows = "".join(f"{q}\t0\t1\n" for q in range(queries)) + "3\t0\t0\n"
        (self.root / "qrels/train.tsv").write_text("query-id\tcorpus-id\tscore\n" + rows)
        out = self.root / f"run-{queries}-{trials}-{len(args)}"
        error = io.StringIO()
        argv = ["rankmill", "tune", str(self.root), "--out", str(out),
                "--trials", str(trials), *args]
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stderr(error), \
                contextlib.redirect_stdout(io.StringIO()):
            main()
        return len(json.loads((out / "run.json").read_text())["trials"]), error.getvalue()

    def test_fewer_queries_than_trials_warns_and_still_tunes(self):
        for args in ([], ["--min-baseline-recall"]):
            with self.subTest(args=args):
                completed, error = self.tune(2, 3, *args)
                self.assertEqual(completed, 3)
                self.assertIn("warning: 2 training queries for 3 trials.", error)

    def test_one_query_is_singular(self):
        self.assertIn("1 training query for 2 trials.", self.tune(1, 2)[1])

    def test_as_many_queries_as_trials_does_not_warn(self):
        self.assertEqual(self.tune(2, 2), (2, ""))


if __name__ == "__main__":
    unittest.main()
