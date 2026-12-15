import json
from math import log2
import tempfile
import unittest
from pathlib import Path

from rankmill import Index, Recipe
from rankmill.data import judgments
from rankmill.experiment import compare, metrics, tune


class RankingTests(unittest.TestCase):
    def test_order_and_weight(self):
        index = Index({"a": {"text": "red"}, "b": {"title": "red", "text": ""}})
        self.assertEqual(index.search("Red"), ["a", "b"])
        self.assertEqual(index.search("red", Recipe(title=3), k=1), ["b"])
        self.assertEqual(index.search("blue"), [])
        self.assertEqual(index.search("red", k=0), [])

    def test_ties_keep_insertion_order_at_the_cutoff(self):
        from rankmill.formulas import BASE, compile_score

        ids = ["h", "k", "a", "c", "j", "b", "g", "f", "l", "e", "d", "i"]
        index = Index({key: {"text": "lake"} for key in ids})
        for name, args in [("default", ()), ("compiled", (compile_score(BASE),))]:
            with self.subTest(scorer=name):
                self.assertEqual(index.search("lake", *args), ids[:10])
                self.assertEqual(index.search("lake", *args, k=3), ids[:3])

    def test_metrics(self):
        score, recall = metrics(["wrong", "a"], {"a": 1})
        self.assertAlmostEqual(score, 0.6309297536)
        self.assertEqual(recall, 1)
        self.assertEqual(metrics([], {"a": 1}), (0, 0))
        self.assertEqual(metrics(["a", "b"], {"a": 2, "b": 1}), (1, 1))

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

    def test_conflicting_judgments(self):
        path = self.root / "qrels/train.tsv"
        for first, second in [(1, 3), (3, 1), (0, 1), (1, 0)]:
            with self.subTest(first=first, second=second):
                path.write_text(
                    self.header + f"0\t0\t{first}\n0\t1\t2\n\n0\t0\t{second}\n"
                )
                with self.assertRaisesRegex(ValueError, r"train\.tsv:5 .*conflicting"):
                    judgments(path, {"0", "1"}, {"0"})

    def test_identical_judgments_count_once_and_zeros_stay_excluded(self):
        path = self.root / "qrels/test.tsv"
        path.write_text(
            self.header + "0\t0\t2\n0\t1\t0\n1\t0\t0\n0\t0\t2\n0\t1\t0\n"
        )
        self.assertEqual(judgments(path, {"0", "1"}, {"0", "1"}), {"0": {"0": 2}})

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

    def test_holdout_and_escaping(self):
        tune(self.root, self.run, 1, 42)
        test = self.root / "qrels/test.tsv"
        test.write_text(self.header + "0\t1\t1\n")
        with self.assertRaisesRegex(ValueError, "overlapping"):
            compare(self.root, self.run)
        test.write_text(self.header + "1\t1\t1\n")
        compare(self.root, self.run)
        self.assertIn("&lt;script&gt;blue", (self.run / "report.html").read_text())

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
