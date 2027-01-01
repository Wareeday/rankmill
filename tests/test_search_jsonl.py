import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rankmill.__main__ import main
from rankmill.experiment import tune
from rankmill.formulas import BASE, CHOICES


class SearchJsonlTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = self.root / "dataset"
        self.data.mkdir()
        self.out = self.root / "run"

        corpus = [
            {
                "_id": "doc-uni",
                "title": "Café\tguide — 日本語",
                "text": "brewing espresso with fresh beans",
            },
            {
                "_id": "doc-tab",
                "title": "Column1\tColumn2\tNotes",
                "text": "espresso maintenance notes",
            },
            {
                "_id": "doc-notitle",
                "text": "espresso\tfallback\tbody",
            },
        ]
        (self.data / "corpus.jsonl").write_text(
            "\n".join(json.dumps(row, ensure_ascii=False) for row in corpus) + "\n",
            encoding="utf-8",
        )
        (self.data / "queries.jsonl").write_text(
            json.dumps({"_id": "q1", "text": "espresso"}) + "\n",
            encoding="utf-8",
        )
        (self.data / "qrels").mkdir()
        (self.data / "qrels/train.tsv").write_text(
            "query-id\tcorpus-id\tscore\nq1\tdoc-uni\t2\nq1\tdoc-tab\t1\n",
            encoding="utf-8",
        )
        tune(self.data, self.out, 1, 42)

    def _run_cli(self, *args: str) -> str:
        buf = io.StringIO()
        with patch.object(sys, "argv", ["rankmill", *args]), contextlib.redirect_stdout(buf):
            main()
        return buf.getvalue()

    def _search_error(self, out: Path) -> str:
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as caught:
            self._run_cli("search", str(self.data), "espresso", "--out", str(out))
        self.assertEqual(caught.exception.code, 2)
        return stderr.getvalue()

    def test_search_names_both_artifacts_when_output_is_ambiguous(self):
        best = dict(zip(CHOICES, BASE))
        (self.out / "history.json").write_text(json.dumps({"best": best}), encoding="utf-8")
        error = self._search_error(self.out)
        self.assertIn("both history.json and recipe.json", error)
        self.assertIn("--out", error)

        (self.out / "recipe.json").unlink()
        output = self._run_cli("search", str(self.data), "espresso", "--out", str(self.out))
        self.assertIn("doc-uni", output)

    def test_search_suggests_tuning_when_output_has_no_recipe(self):
        empty = self.root / "empty"
        empty.mkdir()
        error = self._search_error(empty)
        self.assertIn("no tuned recipe", error)
        self.assertIn("rankmill tune", error)
        self.assertIn("rankmill overnight", error)
        self.assertIn("--out", error)

    def test_search_rejects_non_object_recipe(self):
        for raw in ("[]", "null", "1", '"recipe"'):
            with self.subTest(raw=raw):
                (self.out / "recipe.json").write_text(raw, encoding="utf-8")
                error = self._search_error(self.out)
                self.assertIn("recipe.json", error)
                self.assertIn("expected a JSON object", error)

    def test_search_rejects_unknown_recipe_fields(self):
        recipe = {
            "k1": 1.2,
            "b": 0.75,
            "title": 1.0,
            "rarity": 1.0,
            "coverage": 0.0,
            "unknown": 1,
        }
        (self.out / "recipe.json").write_text(json.dumps(recipe), encoding="utf-8")
        error = self._search_error(self.out)
        self.assertIn("recipe.json", error)
        self.assertIn("unknown field(s): unknown", error)

    def test_search_rejects_missing_recipe_fields(self):
        (self.out / "recipe.json").write_text("{}", encoding="utf-8")
        error = self._search_error(self.out)
        self.assertIn("recipe.json", error)
        self.assertIn("missing required field(s)", error)
        for field in ("k1", "b", "title", "rarity", "coverage"):
            self.assertIn(field, error)

    def test_search_preserves_a_malformed_recipe_error(self):
        (self.out / "recipe.json").write_text("{", encoding="utf-8")
        error = self._search_error(self.out)
        self.assertIn("recipe.json", error)
        self.assertIn("Expecting property name", error)

    def test_jsonl_emits_rank_id_and_title_preserving_unicode_and_tabs(self):
        output = self._run_cli("search", str(self.data), "espresso", "--out", str(self.out), "--jsonl")
        lines = output.splitlines()
        self.assertEqual(len(lines), 3)

        records = [json.loads(line) for line in lines]
        self.assertEqual([r["rank"] for r in records], [1, 2, 3])
        by_id = {r["id"]: r for r in records}
        self.assertEqual(set(by_id), {"doc-uni", "doc-tab", "doc-notitle"})
        self.assertEqual(by_id["doc-uni"]["title"], "Café\tguide — 日本語")
        self.assertEqual(by_id["doc-tab"]["title"], "Column1\tColumn2\tNotes")
        self.assertEqual(by_id["doc-notitle"]["title"], "espresso\tfallback\tbody")

    def test_jsonl_with_no_results_emits_no_lines(self):
        output = self._run_cli(
            "search", str(self.data), "nonexistenttermxyz", "--out", str(self.out), "--jsonl"
        )
        self.assertEqual(output, "")

    def test_text_results_preserve_two_columns_including_fallback_titles(self):
        output = self._run_cli("search", str(self.data), "espresso", "--out", str(self.out))
        rows = [line.split("\t") for line in output.splitlines()]
        self.assertCountEqual(rows, [
            ["doc-uni", r"Café\tguide — 日本語"],
            ["doc-tab", r"Column1\tColumn2\tNotes"],
            ["doc-notitle", r"espresso\tfallback\tbody"],
        ])

    def test_only_truncated_fallback_titles_get_an_ellipsis(self):
        text = "cat " + "é" * 116
        docs = [
            {"_id": "exact", "text": text},
            {"_id": "long", "title": "", "text": text + "!"},
            {"_id": "named", "title": text + "!", "text": "cat"},
        ]
        (self.data / "corpus.jsonl").write_text(
            "".join(json.dumps(doc) + "\n" for doc in docs), encoding="utf-8"
        )
        args = ("search", str(self.data), "cat", "--out", str(self.out))
        expected = {"exact": text, "long": text[:117] + "...", "named": text + "!"}
        rows = self._run_cli(*args).splitlines()
        records = [json.loads(line) for line in self._run_cli(*args, "--jsonl").splitlines()]
        self.assertEqual(dict(row.split("\t") for row in rows), expected)
        self.assertEqual({r["id"]: r["title"] for r in records}, expected)

    def test_text_escapes_separators_in_id_and_title(self):
        doc = {"_id": "a\t1", "title": "Hello\tworld\r\nsecond line", "text": "cat"}
        (self.data / "corpus.jsonl").write_text(json.dumps(doc) + "\n", encoding="utf-8")
        args = ("search", str(self.data), "cat", "--out", str(self.out))
        self.assertEqual(self._run_cli(*args), r"a\t1" + "\t" + r"Hello\tworld\r\nsecond line" + "\n")
        record = json.loads(self._run_cli(*args, "--jsonl"))
        self.assertEqual((record["id"], record["title"]), (doc["_id"], doc["title"]))

    def test_text_keeps_printable_punctuation_and_escapes_unicode_line_breaks(self):
        doc = {"_id": "book:1", "title": 'Café "uno" / C:\\books\u2028日本語', "text": "cat"}
        (self.data / "corpus.jsonl").write_text(json.dumps(doc) + "\n", encoding="utf-8")
        output = self._run_cli("search", str(self.data), "cat", "--out", str(self.out))
        self.assertEqual(output, "book:1\t" + r'Café "uno" / C:\books\u2028日本語' + "\n")

    def test_no_match_prints_clear_message_with_safe_query(self):
        output = self._run_cli("search", str(self.data), "nonexistenttermxyz", "--out", str(self.out))
        self.assertEqual(
            output.strip(),
            'No matching documents for query "nonexistenttermxyz" (searched 3 documents).',
        )

    def test_no_match_escapes_control_characters_in_query(self):
        output = self._run_cli(
            "search", str(self.data), "bad\n\x1b[31m\tquery\x9b", "--out", str(self.out)
        )
        lines = output.splitlines()
        self.assertEqual(len(lines), 1)
        self.assertNotIn("\x1b", lines[0])
        self.assertNotIn("\x9b", lines[0])
        self.assertIn(r'"bad\n\x1b[31m\tquery\x9b"', lines[0])

    def test_jsonl_warns_on_stderr_only_when_nothing_matches(self):
        for query, warning in [
            ("espresso", ""),
            ("nonexistenttermxyz",
             'No matching documents for query "nonexistenttermxyz" (searched 3 documents).\n'),
            ("!!!", 'No matching documents for query "!!!": '
                    "query has no searchable terms (searched 3 documents).\n"),
            ("", "No matching documents: query is empty (searched 3 documents).\n"),
        ]:
            with self.subTest(query=query):
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr):
                    output = self._run_cli(
                        "search", str(self.data), query, "--out", str(self.out), "--jsonl"
                    )
                self.assertEqual(stderr.getvalue(), warning)
                self.assertEqual(bool(output), not warning)

    def test_empty_and_punctuation_queries_print_clear_messages(self):
        for empty_query in ("", "   "):
            with self.subTest(query=empty_query):
                output = self._run_cli("search", str(self.data), empty_query, "--out", str(self.out))
                self.assertEqual(
                    output.strip(),
                    "No matching documents: query is empty (searched 3 documents).",
                )
                jsonl_output = self._run_cli(
                    "search", str(self.data), empty_query, "--out", str(self.out), "--jsonl"
                )
                self.assertEqual(jsonl_output, "")

        punct_output = self._run_cli("search", str(self.data), "!!! ???", "--out", str(self.out))
        self.assertEqual(
            punct_output.strip(),
            'No matching documents for query "!!! ???": '
            "query has no searchable terms (searched 3 documents).",
        )

    def test_search_rejects_malformed_history(self):
        (self.out / "recipe.json").unlink()
        best = dict(zip(CHOICES, BASE))
        missing = {key: value for key, value in best.items() if key != "b"}
        cases = [
            ("[]", "expected a JSON object"),
            ("{}", "expected a 'best' object"),
            ('{"best": []}', "expected a 'best' object"),
            (json.dumps({"best": {**best, "k1": "raw"}}), "k1"),
            (json.dumps({"best": missing}), "missing required field(s): b"),
            ("{", "invalid history file"),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                (self.out / "history.json").write_text(raw, encoding="utf-8")
                error = self._search_error(self.out)
                self.assertIn("history.json", error)
                self.assertIn(expected, error)

    def test_jsonl_works_with_overnight_tiny_offline_example(self):
        repo_root = Path(__file__).resolve().parents[1]
        tiny = repo_root / "examples" / "tiny-offline"
        tiny_out = self.root / "tiny-run"
        self._run_cli("overnight", str(tiny), "--trials", "2", "--seed", "42", "--out", str(tiny_out))
        output = self._run_cli("search", str(tiny), "bicycle", "--out", str(tiny_out), "--jsonl")
        records = [json.loads(line) for line in output.splitlines()]
        self.assertEqual([r["rank"] for r in records], [1, 2])
        self.assertEqual({r["id"] for r in records}, {"d3", "d4"})
        for rec in records:
            self.assertEqual(set(rec), {"rank", "id", "title"})


if __name__ == "__main__":
    unittest.main()
