from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from rankmill.report import render


class ReportPrintStylesheetTests(unittest.TestCase):
    def _render(self, *, redact_queries=False, source=None):
        run = {
            "seed": 42,
            "best": {"k1": 1.2, "b": 0.75},
            "trials": [
                {"trial": 1, "kept": True, "ndcg": 0.6, "recall": 0.9, "seconds": 0.12}
            ],
        }
        if source is not None:
            run["source"] = source
        summary = {
            "queries": 2,
            "wins": 1,
            "losses": 1,
            "delta": 0.05,
            "interval": [-0.02, 0.12],
            "baseline": {"ndcg": 0.5, "recall": 0.8},
            "selected": {"ndcg": 0.55, "recall": 0.85},
        }
        rows = [
            {"id": "q1", "baseline": 0.5, "selected": 0.7},
            {"id": "q2", "baseline": 0.5, "selected": 0.4},
        ]
        queries = {
            "q1": {"text": "first sample query"},
            "q2": {"text": "second sample query with a long unbroken token " + "x" * 80},
        }
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            render(out, run, summary, rows, queries, redact_queries=redact_queries)
            return (out / "report.html").read_text(encoding="utf-8")

    def test_print_stylesheet_hides_interactive_controls(self):
        html = self._render()
        self.assertIn('<section class="controls">', html)
        self.assertIn("@media print{", html)
        print_css = html.split("@media print{", 1)[1].split("</style>", 1)[0]
        self.assertIn(".controls,#no-matches{display:none!important}", print_css)
        self.assertIn("#queries tr[hidden]{display:table-row!important}", print_css)

    def test_print_stylesheet_sets_page_breaks_headers_and_wrapping(self):
        html = self._render(source="def score(features, size):\n    return size\n")
        print_css = html.split("@media print{", 1)[1].split("</style>", 1)[0]
        self.assertIn("thead{display:table-header-group}", print_css)
        self.assertIn("tr{break-inside:avoid;page-break-inside:avoid}", print_css)
        self.assertIn("break-inside:avoid;page-break-inside:avoid", print_css)
        self.assertIn("h1,h2{break-after:avoid;page-break-after:avoid}", print_css)
        self.assertIn("pre{white-space:pre-wrap;overflow-wrap:anywhere;overflow:visible;", print_css)
        self.assertIn("overflow-wrap:anywhere", print_css)

    def test_print_stylesheet_present_for_redacted_reports(self):
        html = self._render(redact_queries=True)
        self.assertIn("@media print{", html)
        self.assertIn('<section class="controls">', html)


if __name__ == "__main__":
    unittest.main()
