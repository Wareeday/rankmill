import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from rankmill.explain import explain_search
from rankmill.ranking import Index, Recipe


class ExplainSearchTests(unittest.TestCase):
    def test_contributions_sum_to_score_and_match_search_order(self):
        docs = {
            "d1": {"title": "Python search", "text": "python lexical ranker"},
            "d2": {"title": "Cooking", "text": "python soup recipe python"},
            "d3": {"title": "Gardening", "text": "tomatoes and basil"},
        }
        index = Index(docs)
        for recipe in (Recipe(), Recipe(k1=1.5, b=0.6, title=2.0, rarity=1.3, coverage=0.5)):
            explained = explain_search(index, "python search", recipe, k=10)
            self.assertEqual([item["id"] for item in explained], index.search("python search", recipe, k=10))
            self.assertGreaterEqual(len(explained), 2)
            for item in explained:
                term_sum = sum(t["score"] for t in item["terms"])
                field_sum = sum(t["body"] + t["title"] for t in item["terms"])
                self.assertAlmostEqual(term_sum, item["score"], places=12)
                self.assertAlmostEqual(field_sum, item["score"], places=12)

        # d1 matched "search" in title, so title contribution must be positive.
        d1 = next(item for item in explain_search(index, "python search", Recipe()) if item["id"] == "d1")
        search_term = next(t for t in d1["terms"] if t["term"] == "search")
        self.assertGreater(search_term["title"], 0.0)

    def test_cli_explain_jsonl_and_default_unchanged(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            out = root / "out"
            data.mkdir()
            out.mkdir()
            (data / "corpus.jsonl").write_text(
                '{"_id": "d1", "title": "Python search", "text": "lexical ranking"}\n'
                '{"_id": "d2", "title": "Notes", "text": "python notes"}\n',
                encoding="utf-8",
            )
            (out / "recipe.json").write_text(
                json.dumps({"k1": 1.2, "b": 0.75, "title": 1.0, "rarity": 1.0, "coverage": 0.0}),
                encoding="utf-8",
            )
            default = subprocess.run(
                [sys.executable, "-m", "rankmill", "search", str(data), "python search", "--out", str(out)],
                capture_output=True, text=True, check=True,
            )
            self.assertNotIn("body=", default.stdout)
            explained = subprocess.run(
                [
                    sys.executable, "-m", "rankmill", "search", str(data), "python search",
                    "--out", str(out), "--explain", "--jsonl",
                ],
                capture_output=True, text=True, check=True,
            )
            rows = [json.loads(line) for line in explained.stdout.strip().splitlines()]
            self.assertEqual([r["id"] for r in rows], ["d1", "d2"])
            for row in rows:
                self.assertAlmostEqual(sum(t["score"] for t in row["terms"]), row["score"], places=12)
                self.assertAlmostEqual(
                    sum(t["body"] + t["title"] for t in row["terms"]), row["score"], places=12
                )
