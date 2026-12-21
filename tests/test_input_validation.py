import json
import unittest
from dataclasses import asdict
from decimal import Decimal

import numpy as np

import numpy as np

from rankmill import Index, Recipe


class InputValidationTests(unittest.TestCase):
    def test_missing_text_names_document_and_field(self):
        with self.assertRaises((ValueError, TypeError)) as caught:
            Index({"a": {"title": "cat"}})
        message = str(caught.exception)
        self.assertIn("a", message)
        self.assertIn("text", message)

    def test_non_string_text_names_document_and_field(self):
        for bad in (123, None, b"cat", ["cat"]):
            with self.subTest(value=bad):
                with self.assertRaises((ValueError, TypeError)) as caught:
                    Index({"doc-7": {"text": bad}})
                message = str(caught.exception)
                self.assertIn("doc-7", message)
                self.assertIn("text", message)

    def test_whitespace_only_text_names_the_document(self):
        for text in (" ", "\t\n", "\u00a0\u2003"):
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as caught:
                    Index({"doc-4": {"title": "Maps", "text": text}})
                self.assertIn("doc-4", str(caught.exception))
                self.assertIn("text", str(caught.exception))

    def test_validate_text_by_value_for_string_subclasses(self):
        class Body(str):
            def isspace(self):
                return not super().isspace()

        self.assertEqual(Index({"d": {"text": Body("blue")}}).search("blue"), ["d"])
        with self.assertRaisesRegex(ValueError, "doc-5.*text"):
            Index({"doc-5": {"text": Body(" ")}})

    def test_whitespace_around_searchable_text_is_valid(self):
        index = Index({"doc-2": {"text": "  red\t\n"}})
        self.assertEqual(index.search("red"), ["doc-2"])

    def test_non_string_title_names_document_and_field(self):
        for bad in (None, 123, b"cat"):
            with self.subTest(value=bad):
                with self.assertRaises((ValueError, TypeError)) as caught:
                    Index({"doc-9": {"text": "cat", "title": bad}})
                message = str(caught.exception)
                self.assertIn("doc-9", message)
                self.assertIn("title", message)

    def test_search_and_prepare_reject_non_string_query(self):
        index = Index({"a": {"text": "cat"}})
        for bad in (None, b"cat", 123, ["cat"]):
            with self.subTest(value=bad):
                with self.assertRaises((ValueError, TypeError)) as caught:
                    index.search(bad)
                self.assertIn("query", str(caught.exception))
                with self.assertRaises((ValueError, TypeError)) as caught:
                    index.prepare(bad)
                self.assertIn("query", str(caught.exception))

    def test_callable_scorer_requires_one_finite_score_per_document(self):
        index = Index({key: {"text": "cat"} for key in ("a", "b", "c")})
        for scores in (
            [1], [1, 2, 3, 4], [[1, 2, 3]],
            [np.nan, 1, 2], [1, np.inf, 2], [1, 2, -np.inf],
            ["high", "low", "low"],
        ):
            with self.subTest(scores=scores):
                with self.assertRaisesRegex(ValueError, "scorer"):
                    index.search("cat", lambda features, n: np.array(scores))

        self.assertEqual(index.search("cat", lambda features, n: np.array([2, 2, 3])),
                         ["c", "a", "b"])

    def test_valid_documents_missing_title_and_empty_index_still_work(self):
        index = Index({"a": {"text": "red"}, "b": {"title": "red", "text": ""}})
        self.assertEqual(index.search("Red"), ["a", "b"])
        self.assertEqual(index.search("red", Recipe(title=3), k=1), ["b"])
        self.assertEqual(index.search("blue"), [])
        self.assertEqual(Index({}).search("cat"), [])

    def test_recipe_normalizes_decimal_and_numpy_numbers(self):
        recipe = Recipe(
            k1=Decimal("1.2"),
            b=np.int64(1),
            title=np.float32(2.0),
            rarity=Decimal("3.5"),
            coverage=np.float64(0.5),
        )
        for name in ("k1", "b", "title", "rarity", "coverage"):
            self.assertIs(type(getattr(recipe, name)), float)
        self.assertEqual(json.loads(json.dumps(asdict(recipe)))["k1"], 1.2)

        index = Index({"a": {"text": "cat"}})
        plain = Recipe(k1=1.2, b=1, title=2.0, rarity=3.5, coverage=0.5)
        self.assertEqual(index.search("cat", recipe), index.search("cat", plain))


if __name__ == "__main__":
    unittest.main()
