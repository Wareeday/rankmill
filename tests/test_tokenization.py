"""Regression tests for the tokenizer used by both documents and queries."""

import unittest

from rankmill.ranking import Index, tokens


class TokenizationTests(unittest.TestCase):
    def test_casefold_preserves_precomposed_accents(self):
        self.assertEqual(tokens("CAFÉ Straße"), ["café", "strasse"])

    def test_canonically_equivalent_forms_have_identical_tokens(self):
        self.assertEqual(tokens("cafe\u0301"), tokens("café"))
        self.assertEqual(tokens("CAFE\u0301"), ["café"])
        self.assertEqual(tokens("a\u030a"), tokens("å"))

    def test_queries_and_documents_match_across_normalization_forms(self):
        docs = {
            "nfc": {"text": "café", "title": "Åland"},
            "nfd": {"text": "cafe\u0301", "title": "A\u030aland"},
            "unaccented": {"text": "cafe", "title": "Aland"},
        }
        index = Index(docs)
        for query in ("café", "cafe\u0301", "Åland", "A\u030aland"):
            with self.subTest(query=query):
                self.assertEqual(index.search(query), ["nfc", "nfd"])
        self.assertEqual(index.search("cafe"), ["unaccented"])
        # The original text and titles remain available to report renderers.
        self.assertEqual(docs["nfd"]["text"], "cafe\u0301")
        self.assertEqual(docs["nfd"]["title"], "A\u030aland")

    def test_cjk_runs_are_not_segmented_without_separators(self):
        self.assertEqual(tokens("中文搜索、日本語"), ["中文搜索", "日本語"])

    def test_letters_and_digits_can_share_a_token(self):
        self.assertEqual(tokens("R2D2 42 v3"), ["r2d2", "42", "v3"])

    def test_straight_and_curly_apostrophes_split_words(self):
        self.assertEqual(tokens("Don't can’t"), ["don", "t", "can", "t"])

    def test_hyphens_split_words(self):
        self.assertEqual(tokens("state-of-the-art"), ["state", "of", "the", "art"])

    def test_underscores_stay_inside_tokens(self):
        self.assertEqual(tokens("Snake_Case"), ["snake_case"])

    def test_repeated_whitespace_does_not_create_empty_tokens(self):
        self.assertEqual(tokens("  Alpha\t\tBeta\n  Alpha  "), ["alpha", "beta", "alpha"])
