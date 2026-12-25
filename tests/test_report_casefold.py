import json
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from rankmill.report import render


class ReportCaseFoldTests(unittest.TestCase):
    def test_report_filter_case_folds_ascii_and_non_ascii_pairs(self):
        run = {
            "seed": 42,
            "best": {"k1": 1.2},
            "trials": [{"trial": 1, "kept": True, "ndcg": 0.8, "recall": 1.0, "seconds": 0.1}],
        }
        summary = {
            "queries": 6,
            "wins": 3,
            "losses": 1,
            "delta": 0.05,
            "interval": [-0.1, 0.2],
            "baseline": {"ndcg": 0.5, "recall": 0.8},
            "selected": {"ndcg": 0.55, "recall": 0.85},
        }
        query_texts = [
            "Straße Berlin",
            "İstanbul guide",
            "Δίας λόγος",
            "AlphaExact Query",
            "x²",
            "x2",
        ]
        rows = [
            {"id": f"q{i}", "baseline": 0.5, "selected": 0.6 if i % 2 == 0 else 0.4}
            for i in range(1, 7)
        ]
        rows[3]["selected"] = 0.5
        queries = {f"q{i}": {"text": text} for i, text in enumerate(query_texts, 1)}

        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            render(out, run, summary, rows, queries)
            html = (out / "report.html").read_text(encoding="utf-8")

        self.assertIn("function caseFold(value)", html)
        self.assertIn("caseFold(querySearch.value)", html)
        self.assertIn("caseFold(row.cells[0].textContent)", html)

        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")

        script_match = re.search(r"<script>(.*)</script>", html, re.DOTALL)
        self.assertIsNotNone(script_match)
        script = script_match.group(1)

        harness = f"""
const listeners = {{}};
const rows = {json.dumps(query_texts)}.map((text, idx) => ({{
  hidden: false,
  className: idx === 1 ? "loss" : (idx === 3 ? "tie" : "win"),
  cells: [{{ textContent: text }}],
}}));
const elements = {{
  "#result-filter": {{ value: "", addEventListener: (ev, fn) => {{ listeners["filter:" + ev] = fn; }} }},
  "#sort-order": {{ value: "default", addEventListener: (ev, fn) => {{ listeners["sort:" + ev] = fn; }} }},
  "#query-search": {{ value: "", addEventListener: (ev, fn) => {{ listeners["search:" + ev] = fn; }} }},
  "#reset-filters": {{ addEventListener: (ev, fn) => {{ listeners["reset:" + ev] = fn; }} }},
  "#queries": {{ querySelectorAll: () => rows, appendChild: () => {{}} }},
  "#no-matches": {{ hidden: true }},
}};
global.document = {{
  querySelector: (sel) => elements[sel],
  querySelectorAll: (sel) => (sel === "#queries tr" ? rows : []),
}};
{script}
function visibleFor(term, filter = "") {{
  elements["#result-filter"].value = filter;
  elements["#query-search"].value = term;
  applyFilters();
  return rows.filter(r => !r.hidden).map(r => r.cells[0].textContent);
}}
const results = {{
  exact: visibleFor("AlphaExact"),
  mixedAscii: visibleFor("aLpHaExAcT"),
  sharpS: visibleFor("STRASSE"),
  capitalSharpS: visibleFor("STRAẞE"),
  turkishI: visibleFor("istanbul"),
  greekSigma: visibleFor("ΛΌΓΟΣ"),
  greekFinalSigma: visibleFor("λόγοσ"),
  superscriptTwo: visibleFor("x²"),
  asciiTwo: visibleFor("x2"),
}};
console.log(JSON.stringify(results));
"""
        proc = subprocess.run(
            [node],
            input=harness,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        results = json.loads(proc.stdout)
        self.assertEqual(results["exact"], ["AlphaExact Query"])
        self.assertEqual(results["mixedAscii"], ["AlphaExact Query"])
        self.assertEqual(results["sharpS"], ["Straße Berlin"])
        self.assertEqual(results["capitalSharpS"], ["Straße Berlin"])
        self.assertEqual(results["turkishI"], ["İstanbul guide"])
        self.assertEqual(results["greekSigma"], ["Δίας λόγος"])
        self.assertEqual(results["greekFinalSigma"], ["Δίας λόγος"])
        self.assertEqual(results["superscriptTwo"], ["x²"])
        self.assertEqual(results["asciiTwo"], ["x2"])
