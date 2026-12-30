import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from rankmill.__main__ import main

HEADER = "query-id\tcorpus-id\tscore\n"


class SplitCheckTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "run"
        (self.root / "qrels").mkdir()
        (self.root / "corpus.jsonl").write_text(json.dumps({"_id": "0", "text": "red"}))
        (self.root / "queries.jsonl").write_text(
            "\n".join(json.dumps({"_id": str(i), "text": "red"}) for i in range(8))
        )

    def qrels(self, train, test):
        for name, rows in [("train", train), ("test", test)]:
            (self.root / f"qrels/{name}.tsv").write_text(
                HEADER + "".join(f"{q}\t0\t{grade}\n" for q, grade in rows)
            )

    def run_cli(self, *args):
        error = io.StringIO()
        argv = ["rankmill", args[0], str(self.root), "--out", str(self.out),
                "--trials", "1", *args[1:]]
        code = 0
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stderr(error), \
                contextlib.redirect_stdout(io.StringIO()):
            try:
                main()
            except SystemExit as exit_:
                code = exit_.code
        return code, error.getvalue()

    def test_overlap_stops_each_command_before_search_and_output(self):
        # The shared query has only zero grades on one side.
        for split, train, test in [
            ("train", [(0, 1), (1, 0)], [(1, 1)]),
            ("test", [(0, 1)], [(1, 1), (0, 0)]),
        ]:
            self.qrels(train, test)
            for command in (["tune"], ["tune", "--min-baseline-recall"], ["overnight"]):
                with self.subTest(split=split, command=command), \
                        mock.patch("rankmill.ranking.Index.__init__") as index:
                    code, error = self.run_cli(*command)
                    self.assertEqual(code, 2)
                    self.assertRegex(error, "overlapping train and test query IDs: '[01]'")
                    index.assert_not_called()
                    self.assertFalse(self.out.exists())

    def test_message_names_five_queries_and_counts_the_rest(self):
        rows = [(i, 1) for i in range(7)]
        self.qrels(rows, rows)
        _, error = self.run_cli("tune")
        self.assertIn("IDs: '0', '1', '2', '3', '4' and 2 more", error)

    def test_disjoint_splits_and_a_missing_test_file_still_tune(self):
        self.qrels([(0, 1)], [(1, 1)])
        self.assertEqual(
            self.run_cli("tune"),
            (0, "dataset: 1 documents, 8 queries, 1 train qrels, 1 test qrels\n"),
        )
        (self.root / "qrels/test.tsv").unlink()
        self.out = self.root / "second"
        self.assertEqual(
            self.run_cli("tune"),
            (0, "dataset: 1 documents, 8 queries, 1 train qrels, 0 test qrels\n"),
        )


if __name__ == "__main__":
    unittest.main()
