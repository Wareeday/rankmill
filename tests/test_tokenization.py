"""Regression tests for the tokenizer used by both documents and queries."""

import unittest

from rankmill.ranking import tokens


class TokenizationTests(unittest.TestCase):
    def test_casefold_preserves_precomposed_accents(self):
        self.assertEqual(tokens("CAFÉ Straße"), ["café", "strasse"])

    def test_combining_marks_do_not_normalize_to_precomposed_letters(self):
        self.assertEqual(tokens("cafe\u0301"), ["cafe"])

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

    def test_rejects_non_string_input_clearly(self):
        for bad in (None, 123, 3.14, b"hello", ["hello"]):
            with self.subTest(value=bad):
                with self.assertRaises(TypeError) as caught:
                    tokens(bad)
                message = str(caught.exception)
                self.assertIn("string", message)
                self.assertIn(type(bad).__name__, message)
