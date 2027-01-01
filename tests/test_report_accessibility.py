from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from rankmill.report import render


class ReportTableAccessibilityTests(unittest.TestCase):
    def _render(self, redact_queries, source=None):
        run = {
            "seed": 42,
            "best": {"k1": 1.2},
            "trials": [
                {"trial": 1, "kept": True, "ndcg": 0.6, "recall": 0.9, "seconds": 0.12}
            ],
        }
        if source is not None:
            run["source"] = source
        summary = {
            "queries": 1,
            "wins": 1,
            "losses": 0,
            "delta": 0.1,
            "interval": [0.0, 0.2],
            "baseline": {"ndcg": 0.5, "recall": 0.8},
            "selected": {"ndcg": 0.6, "recall": 0.9},
        }
        rows = [{"id": "q1", "baseline": 0.5, "selected": 0.6}]
        queries = {"q1": {"text": "normal query"}}
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            render(out, run, summary, rows, queries, redact_queries=redact_queries)
            return (out / "report.html").read_text(encoding="utf-8")

    def test_tables_have_captions_and_column_scope(self):
        for redact_queries in (False, True):
            with self.subTest(redact_queries=redact_queries):
                html = self._render(redact_queries)
                self.assertIn(
                    '<table><caption class="visually-hidden">Training history</caption>',
                    html,
                )
                self.assertIn(
                    '<table><caption class="visually-hidden">Query changes</caption>',
                    html,
                )
                self.assertEqual(html.count('<th scope="col">'), 8)
                self.assertNotIn("<th>", html)

    def test_scorer_source_scrolls_by_keyboard_and_keeps_its_indentation(self):
        source = "def score(features, size):\n    return " + " + ".join(["size"] * 60) + "\n"
        html = self._render(False, source)
        block = html.split("<pre ", 1)[1].split("</pre>", 1)[0]
        attributes, text = block.split(">", 1)
        self.assertIn('tabindex="0"', attributes)
        self.assertIn('role="region"', attributes)
        self.assertIn('aria-label="Winning Python scorer source"', attributes)
        self.assertEqual(text, source)
        self.assertIn("pre{max-width:100%;overflow:auto;", html)
        self.assertNotIn("<pre", self._render(True, source))


    def test_query_table_states_win_loss_and_tie_in_text(self):
        run = {
            "seed": 42,
            "best": {"k1": 1.2},
            "trials": [
                {"trial": 1, "kept": True, "ndcg": 0.6, "recall": 0.9, "seconds": 0.12}
            ],
        }
        summary = {
            "queries": 3,
            "wins": 1,
            "losses": 1,
            "delta": 0.0,
            "interval": [-0.1, 0.1],
            "baseline": {"ndcg": 0.5, "recall": 0.8},
            "selected": {"ndcg": 0.5, "recall": 0.8},
        }
        rows = [
            {"id": "q_win", "baseline": 0.4, "selected": 0.6},
            {"id": "q_loss", "baseline": 0.6, "selected": 0.4},
            {"id": "q_tie", "baseline": 0.5, "selected": 0.5},
        ]
        queries = {
            "q_win": {"text": "better query"},
            "q_loss": {"text": "worse query"},
            "q_tie": {"text": "tied query"},
        }
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            render(out, run, summary, rows, queries)
            html = (out / "report.html").read_text(encoding="utf-8")
        self.assertIn("<td>+0.200 (win)</td>", html)
        self.assertIn("<td>-0.200 (loss)</td>", html)
        self.assertIn("<td>+0.000 (tie)</td>", html)

if __name__ == "__main__":
    unittest.main()