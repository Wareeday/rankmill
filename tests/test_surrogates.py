import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from rankmill.data import read_rows


class JsonlSurrogateTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_bad_strings_report_the_field_and_code_point(self):
        path = self.root / "corpus.jsonl"
        for fields, field, code in [
            ({"_id": "\ud801"}, "_id", "U+D801"),
            ({"title": "\udc00"}, "title", "U+DC00"),
            ({"meta": [{"tag": "\udfff"}]}, "tag", "U+DFFF"),
            ({"meta": {"\ud800": 0}}, "meta", "U+D800"),
        ]:
            with self.subTest(field=field):
                row = {"_id": "d", "text": "PRIVATE BODY", **fields}
                path.write_text("\n" + json.dumps(row) + "\n", encoding="utf-8")
                with self.assertRaises(ValueError) as caught:
                    read_rows(path)
                message = str(caught.exception)
                self.assertIn(f"{path}:2", message)
                self.assertIn(field, message)
                self.assertIn(code, message)
                self.assertNotIn("PRIVATE BODY", message)
                message.encode("utf-8")

    def test_escaped_pair_and_literal_non_bmp_round_trip(self):
        path = self.root / "queries.jsonl"
        path.write_text(r'{"_id":"\ud83d\ude80","text":"🚀","title":"\\ud800"}',
                        encoding="utf-8")
        row = read_rows(path)["🚀"]
        self.assertEqual(row, {"_id": "🚀", "text": "🚀", "title": r"\ud800"})
        self.assertEqual(json.loads(json.dumps(row, ensure_ascii=False).encode("utf-8")), row)

    def test_deeply_nested_strings_accepted_by_the_json_decoder(self):
        path = self.root / "queries.jsonl"
        depth = sys.getrecursionlimit() + 100
        def row(escape):
            return '{"_id":"q","text":"ok","meta":' + "[" * depth + '"' + escape + '"' + "]" * depth + "}"

        # Older JSON decoders share Python's recursion budget.
        try:
            json.loads(row(r"\ud83d\ude80"))
        except RecursionError:
            depth //= 2
        path.write_text(row(r"\ud83d\ude80"), encoding="utf-8")
        value = read_rows(path)["q"]["meta"]
        for _ in range(depth):
            value = value[0]
        self.assertEqual(value, "🚀")

        path.write_text(row(r"\ud800"), encoding="utf-8")
        with self.assertRaises(ValueError) as caught:
            read_rows(path)
        message = str(caught.exception)
        self.assertIn(f"{path}:1", message)
        self.assertIn("meta", message)
        self.assertIn("U+D800", message)

    def test_tune_without_test_qrels_rejects_bad_query_before_creating_output(self):
        (self.root / "corpus.jsonl").write_text('{"_id":"d","text":"ok"}', encoding="utf-8")
        queries = self.root / "queries.jsonl"
        queries.write_text(r'{"_id":"q","text":"\udc00"}', encoding="utf-8")
        (self.root / "qrels").mkdir()
        (self.root / "qrels/train.tsv").write_text(
            "query-id\tcorpus-id\tscore\nq\td\t1\n", encoding="utf-8"
        )
        out = self.root / "new-output"
        proc = subprocess.run(
            [sys.executable, "-m", "rankmill", "tune", str(self.root), "--out", str(out)],
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(proc.returncode, 2, proc.stderr)
        self.assertIn(f"{queries}:1 row['text'] contains lone surrogate U+DC00", proc.stderr)
        self.assertFalse(out.exists())

    def test_training_rejects_bad_query_before_creating_output(self):
        (self.root / "corpus.jsonl").write_text('{"_id":"d","text":"one"}\n', encoding="utf-8")
        path = self.root / "queries.jsonl"
        path.write_text('{"_id":"q","text":"one"}\n\n' + r'{"_id":"q2","text":"\uD800"}',
                        encoding="utf-8")
        qrels = self.root / "qrels"
        qrels.mkdir()
        for split, query in [("train", "q"), ("test", "q2")]:
            (qrels / f"{split}.tsv").write_text(
                f"query-id\tcorpus-id\tscore\n{query}\td\t1\n", encoding="utf-8"
            )
        for command, flags in [("overnight", []), ("overnight", ["--low-memory"]),
                               ("tune", []), ("tune", ["--min-baseline-recall"])]:
            with self.subTest(command=command, flags=flags):
                out = self.root / (command + "".join(flags))
                result = subprocess.run(
                    [sys.executable, "-m", "rankmill", command, str(self.root),
                     "--out", str(out), "--trials", "1", *flags],
                    capture_output=True, text=True, timeout=30,
                )
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertEqual(result.stdout, "")
                self.assertIn(f"{path}:3", result.stderr)
                self.assertIn("text", result.stderr)
                self.assertIn("U+D800", result.stderr)
                self.assertFalse(out.exists())
