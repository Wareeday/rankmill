import contextlib
import io
import json
from math import log2
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

from rankmill import Index, Recipe
from rankmill.experiment import compare, engine_id, metrics, tune


class RankingTests(unittest.TestCase):
    def test_order_and_weight(self):
        index = Index({"a": {"text": "red"}, "b": {"title": "red", "text": ""}})
        self.assertEqual(index.search("Red"), ["a", "b"])
        self.assertEqual(index.search("red", Recipe(title=3), k=1), ["b"])
        self.assertEqual(index.search("blue"), [])

    def test_engine_id_changes_when_data_py_changes(self):
        # data.py decides how rows and judgments are parsed, so a resumed
        # tune run must see a different engine ID after editing it.
        real_read = Path.read_bytes

        def fake_read(path):
            if path.name == "data.py":
                return b"changed parsing rules"
            return real_read(path)

        with mock.patch.object(Path, "read_bytes", fake_read):
            changed = engine_id()
        self.assertNotEqual(changed, engine_id())

    def test_empty_index_search_is_quiet(self):
        # Index is public API: an empty one must not leak numpy
        # warnings (mean of empty slice, invalid scalar divide).
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            index = Index({})
            self.assertEqual(index.search("cat"), [])

    def test_recipe_rejects_invalid_values(self):
        invalid = [
            ({"k1": float("nan")}, "k1"),
            ({"k1": float("inf")}, "k1"),
            ({"k1": 0}, "k1"),
            ({"k1": -1}, "k1"),
            ({"b": -0.1}, "b"),
            ({"b": 1.5}, "b"),
            ({"b": float("nan")}, "b"),
            ({"title": -1}, "title"),
            ({"title": float("-inf")}, "title"),
            ({"rarity": -0.5}, "rarity"),
            ({"coverage": -1}, "coverage"),
        ]
        for kwargs, field in invalid:
            with self.subTest(**kwargs):
                with self.assertRaisesRegex(ValueError, f"recipe {field} "):
                    Recipe(**kwargs)

    def test_recipe_accepts_valid_edge_values(self):
        self.assertEqual(Recipe().k1, 1.2)
        recipe = Recipe(k1=2.5, b=0, title=0, rarity=2, coverage=2)
        self.assertEqual((recipe.b, recipe.title, recipe.coverage), (0, 0, 2))
        self.assertEqual(Recipe(b=1).b, 1)

    def test_ties_keep_insertion_order_at_the_cutoff(self):
        from rankmill.formulas import BASE, compile_score

        ids = ["h", "k", "a", "c", "j", "b", "g", "f", "l", "e", "d", "i"]
        index = Index({key: {"text": "lake"} for key in ids})
        for name, args in [("default", ()), ("compiled", (compile_score(BASE),))]:
            with self.subTest(scorer=name):
                self.assertEqual(index.search("lake", *args), ids[:10])
                self.assertEqual(index.search("lake", *args, k=3), ids[:3])

    def test_metrics_count_each_document_once(self):
        self.assertEqual(metrics(["a", "a"], {"a": 1}), (1, 1))

    def test_metrics_keep_ranks_after_a_repeat(self):
        score, recall = metrics(["a", "a", "b"], {"a": 3, "b": 1})
        self.assertAlmostEqual(score, (3 + 1 / log2(4)) / (3 + 1 / log2(3)))
        self.assertEqual(recall, 1)

    def test_metrics_do_not_promote_rank_eleven_after_repeats(self):
        score, recall = metrics(["a"] * 10 + ["b"], {"a": 1, "b": 1})
        self.assertAlmostEqual(score, 1 / (1 + 1 / log2(3)))
        self.assertEqual(recall, 0.5)

    def test_metrics(self):
        score, recall = metrics(["wrong", "a"], {"a": 1})
        self.assertAlmostEqual(score, 0.6309297536)
        self.assertEqual(recall, 1)
        self.assertEqual(metrics([], {"a": 1}), (0, 0))
        self.assertEqual(metrics(["a", "b"], {"a": 2, "b": 1}), (1, 1))

    def test_metrics_reject_invalid_relevance_grades(self):
        for grade in (-2, float("nan"), float("inf"), -float("inf")):
            with self.subTest(grade=grade):
                with self.assertRaisesRegex(
                    ValueError, rf"'unranked': {grade!r}"
                ):
                    metrics(["a"], {"a": 1, "unranked": grade})

    def test_metrics_without_positive_labels_is_zero(self):
        # No judgments, or every grade 0: no ranking signal, no crash.
        self.assertEqual(metrics(["a"], {}), (0.0, 0.0))
        self.assertEqual(metrics(["a", "b"], {"a": 0, "b": 0}), (0.0, 0.0))
        # Queries with positives are unchanged.
        score, recall = metrics(["a"], {"a": 2})
        self.assertAlmostEqual(score, 1.0)
        self.assertEqual(recall, 1)

    def test_top_rejects_non_integer_k(self):
        index = Index({"a": {"text": "red"}})
        for bad in (2.5, True, "3"):
            with self.subTest(k=bad):
                with self.assertRaisesRegex(ValueError, "k must be a whole number"):
                    index.search("red", k=bad)

    def test_top_and_search_require_a_positive_limit(self):
        index = Index({"a": {"text": "red"}})
        for limit in (0, -3):
            with self.subTest(limit=limit):
                with self.assertRaisesRegex(ValueError, "k must be positive"):
                    index.search("red", k=limit)
                with self.assertRaisesRegex(ValueError, "k must be positive"):
                    index.top(None, Recipe(), k=limit)
        self.assertEqual(index.search("red", k=1), ["a"])
        self.assertEqual(index.search("red", k=2), ["a"])

    def test_metrics_recall_ignores_zero_grade_judgments(self):
        # d2 was judged and found not relevant: it is not a document the
        # ranking failed to find, so a perfect ranking has recall 1.0.
        ndcg, recall = metrics(["d1"], {"d1": 1, "d2": 0})
        self.assertEqual(ndcg, 1.0)
        self.assertEqual(recall, 1.0)
        # All zero grades stay the special case: both scores are 0.
        self.assertEqual(metrics(["d1"], {"d1": 0, "d2": 0}), (0.0, 0.0))

    def test_metrics_use_graded_relevance_at_rank_ten(self):
        labels = {"low": 1, "high": 3}
        fillers = [f"unjudged-{i}" for i in range(9)]
        ideal_dcg = 3 + 1 / log2(3)  # high at rank 1, low at rank 2

        for rank, dcg, expected_recall in [
            (11, 1, 0.5),
            (10, 1 + 3 / log2(11), 1.0),
        ]:
            with self.subTest(high_grade_rank=rank):
                ranked = ["low", *fillers]
                ranked.insert(rank - 1, "high")
                ndcg, recall = metrics(ranked, labels)
                self.assertAlmostEqual(ndcg, dcg / ideal_dcg, places=12)
                self.assertEqual(recall, expected_recall)


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.run = self.root / "run"
        for filename, data in [
            ("corpus", ["red", "blue"]),
            ("queries", ["red", "<script>blue</script>"]),
        ]:
            rows = [
                json.dumps({"_id": str(i), "text": value})
                for i, value in enumerate(data)
            ]
            (self.root / f"{filename}.jsonl").write_text("\n".join(rows))
        (self.root / "qrels").mkdir()
        self.header = "query-id\tcorpus-id\tscore\n"
        (self.root / "qrels/train.tsv").write_text(self.header + "0\t0\t1\n")

    def test_resume_reports_exhausted_trial_cap(self):
        from rankmill.recall_tune import tune_recall

        for runner in (tune, tune_recall):
            out = self.root / runner.__name__
            runner(self.root, out, 2, 42)
            state = out / "run.json"
            saved = state.read_bytes()
            for cap in (2, 1):
                with self.subTest(runner=runner.__name__, cap=cap):
                    log = io.StringIO()
                    with contextlib.redirect_stdout(log):
                        runner(self.root, out, cap, 42)
                    self.assertIn("2 trials already completed", log.getvalue())
                    self.assertIn(f"--trials {cap}", log.getvalue())
                    self.assertIn("above 2", log.getvalue())
                    self.assertEqual(state.read_bytes(), saved)
            log = io.StringIO()
            with contextlib.redirect_stdout(log):
                runner(self.root, out, 3, 42)
            self.assertNotIn("already completed", log.getvalue())
            self.assertEqual(len(json.loads(state.read_text())["trials"]), 3)

    def test_resume_without_test_labels(self):
        tune(self.root, self.run, 2, 42)
        tune(self.root, self.run, 6, 42)
        tune(self.root, self.root / "reference", 6, 42)

        def results(folder):
            run = json.loads((folder / "run.json").read_text())
            return [(row["recipe"], row["ndcg"]) for row in run["trials"]]

        self.assertEqual(results(self.run), results(self.root / "reference"))
        with self.assertRaises(ValueError):
            tune(self.root, self.run, 8, 9)

    def test_overlap_includes_zero_grade_queries_on_either_side(self):
        for split, train, test in [
            ("train", "0\t0\t1\n1\t0\t0\n", "1\t1\t1\n"),
            ("test", "0\t0\t1\n", "1\t1\t1\n0\t1\t0\n"),
        ]:
            with self.subTest(split=split):
                (self.root / "qrels/train.tsv").write_text(self.header + train)
                (self.root / "qrels/test.tsv").write_text(self.header + test)
                out = self.root / split
                tune(self.root, out, 1, 42)
                with self.assertRaisesRegex(ValueError, "overlapping train and test query IDs"):
                    compare(self.root, out)

    def test_disjoint_zero_grade_query_is_not_scored(self):
        with (self.root / "queries.jsonl").open("a") as stream:
            stream.write('\n{"_id": "2", "text": "green"}\n')
        (self.root / "qrels/test.tsv").write_text(self.header + "1\t1\t1\n2\t0\t0\n")
        tune(self.root, self.run, 1, 42)
        compare(self.root, self.run)
        report = json.loads((self.run / "test.json").read_text())
        self.assertEqual([row["id"] for row in report["results"]], ["1"])

    def test_holdout_and_escaping(self):
        tune(self.root, self.run, 1, 42)
        test = self.root / "qrels/test.tsv"
        test.write_text(self.header + "0\t1\t1\n")
        with self.assertRaisesRegex(ValueError, "overlapping"):
            compare(self.root, self.run)
        test.write_text(self.header + "1\t1\t1\n")
        compare(self.root, self.run)
        self.assertIn("&lt;script&gt;blue", (self.run / "report.html").read_text())

    def test_tune_cli_rejects_unknown_query_id(self):
        import subprocess
        import sys

        qrels = self.root / "qrels/train.tsv"
        qrels.write_text(self.header + "q999\t0\t1\n")
        result = subprocess.run(
            [
                sys.executable, "-m", "rankmill", "tune", str(self.root),
                "--out", str(self.run), "--trials", "1", "--seed", "42",
            ],
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn(str(qrels), result.stderr)
        self.assertIn("q999", result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        self.assertFalse((self.run / "run.json").exists())
        self.assertFalse((self.run / "recipe.json").exists())

    def test_holdout_cli_rejects_unknown_document_id(self):
        import subprocess
        import sys

        cli = [sys.executable, "-m", "rankmill"]
        target = [str(self.root), "--out", str(self.run)]
        tuned = subprocess.run(
            [*cli, "tune", *target, "--trials", "1", "--seed", "42"],
            capture_output=True, text=True,
        )
        self.assertEqual(tuned.returncode, 0, tuned.stderr)

        qrels = self.root / "qrels/test.tsv"
        qrels.write_text(self.header + "1\td999\t1\n")
        result = subprocess.run(
            [*cli, "test", *target], capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn(str(qrels), result.stderr)
        self.assertIn("d999", result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        self.assertFalse((self.run / "test.json").exists())
        self.assertFalse((self.run / "report.html").exists())

    def test_search_limit_option(self):
        import subprocess
        import sys

        tune(self.root, self.run, 1, 42)
        base = [
            sys.executable, "-m", "rankmill", "search",
            str(self.root), "red blue", "--out", str(self.run),
        ]
        full = subprocess.run(base, capture_output=True, text=True)
        self.assertEqual(full.returncode, 0, full.stderr)
        self.assertEqual(len(full.stdout.splitlines()), 2)
        limited = subprocess.run(base + ["--limit", "1"], capture_output=True, text=True)
        self.assertEqual(limited.returncode, 0, limited.stderr)
        self.assertEqual(len(limited.stdout.splitlines()), 1)
        jsonl = subprocess.run(
            base + ["--limit", "1", "--jsonl"], capture_output=True, text=True
        )
        self.assertEqual(jsonl.returncode, 0, jsonl.stderr)
        self.assertEqual(len(jsonl.stdout.splitlines()), 1)
        for bad in ("0", "-1"):
            with self.subTest(bad=bad):
                result = subprocess.run(
                    base + ["--limit", bad], capture_output=True, text=True
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn("--limit", result.stderr)

    def test_search_reports_no_results(self):
        # Covers the CLI search path (rankmill.__main__), the only one
        # left: the duplicate experiment.search was removed in #57.
        from rankmill.__main__ import _search_text

        tune(self.root, self.run, 1, 42)

        def run_search(query):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                _search_text(self.root, self.run, query)
            return out.getvalue()

        self.assertIn("No matching documents for query", run_search("green"))
        self.assertIn("query is empty", run_search(""))
        self.assertIn("query is empty", run_search("   "))
        # A matching query keeps the current tab-separated format.
        self.assertEqual(run_search("red"), "0\tred\n")

    def test_overnight_resume_and_export(self):
        from runpy import run_path

        from rankmill.night import overnight

        (self.root / "qrels/test.tsv").write_text(self.header + "1\t1\t1\n")
        overnight(self.root, self.run, 1e-12, None, 42)
        history = self.run / "history.json"
        self.assertEqual(len(json.loads(history.read_text())["trials"]), 1)
        overnight(self.root, self.run, 1, 12, 42)
        run = json.loads(history.read_text())
        self.assertEqual(len(run["trials"]), 12)
        self.assertEqual(run["best"], run["trials"][0]["recipe"])
        scorer = run_path(str(self.run / "best.py"))["score"]
        self.assertEqual(Index({"a": {"text": "red"}}).search("red", scorer), ["a"])
        with self.assertRaisesRegex(ValueError, "seed"):
            overnight(self.root, self.run, 1, 13, 43)

    def test_generated_formulas(self):
        from itertools import product

        from rankmill.formulas import BASE, FREQUENCY, POOL, WEIGHT, compile_score

        index = Index(
            {"a": {"title": "hello", "text": "world"}, "b": {"text": "world"}}
        )
        self.assertEqual(
            index.search("hello world"),
            index.search("hello world", compile_score(BASE)),
        )
        for ops in product(FREQUENCY, WEIGHT, POOL):
            scorer = compile_score(BASE[:5] + ops)
            self.assertEqual(index.search("hello world", scorer), ["a", "b"])
        with self.assertRaises(ValueError):
            compile_score(BASE[:-1] + ("invalid",))

    def test_extreme_recipe_values_rejected_before_overflow(self):
        for field in ("k1", "title", "rarity", "coverage"):
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, field):
                    Recipe(**{field: 1e308})

    def test_impossible_hours_and_trials_rejected_before_indexing(self):
        import subprocess
        import sys

        missing_data = self.root / "does-not-exist"
        cases = [
            (["overnight", str(missing_data), "--hours", "0"], "--hours"),
            (["overnight", str(missing_data), "--hours", "-1"], "--hours"),
            (["overnight", str(missing_data), "--hours", "nan"], "--hours"),
            (["overnight", str(missing_data), "--hours", "inf"], "--hours"),
            (["overnight", str(missing_data), "--hours", "100000"], "--hours"),
            (["overnight", str(missing_data), "--trials", "0"], "--trials"),
            (["overnight", str(missing_data), "--trials", "-5"], "--trials"),
            (["overnight", str(missing_data), "--trials", "10000000"], "--trials"),
            (["tune", str(missing_data), "--trials", "0"], "--trials"),
            (["tune", str(missing_data), "--trials", "-5"], "--trials"),
            (["tune", str(missing_data), "--trials", "10000000"], "--trials"),
        ]
        for args, flag in cases:
            with self.subTest(args=args):
                result = subprocess.run(
                    [sys.executable, "-m", "rankmill", *args],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn(flag, result.stderr)
