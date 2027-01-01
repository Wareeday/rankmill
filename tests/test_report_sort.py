import json
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from rankmill.report import render


class ReportSortTests(unittest.TestCase):
    def test_sort_by_score_change_preserves_default_and_tie_order(self):
        run = {
            "seed": 42,
            "best": {"k1": 1.2},
            "trials": [{"trial": 1, "kept": True, "ndcg": 0.8, "recall": 1.0, "seconds": 0.1}],
        }
        summary = {
            "queries": 4,
            "wins": 2,
            "losses": 1,
            "delta": 0.1,
            "interval": [-0.1, 0.3],
            "baseline": {"ndcg": 0.5, "recall": 0.8},
            "selected": {"ndcg": 0.6, "recall": 0.9},
        }
        rows = [
            {"id": "q1", "baseline": 0.5, "selected": 0.7},  # +0.2 (first tie)
            {"id": "q2", "baseline": 0.6, "selected": 0.4},  # -0.2
            {"id": "q3", "baseline": 0.4, "selected": 0.6},  # +0.2 (second tie)
            {"id": "q4", "baseline": 0.5, "selected": 0.5},  #  0.0
        ]
        queries = {
            "q1": {"text": "tie-first"},
            "q2": {"text": "worst"},
            "q3": {"text": "tie-second"},
            "q4": {"text": "neutral"},
        }

        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            render(out, run, summary, rows, queries)
            html = (out / "report.html").read_text(encoding="utf-8")

        self.assertIn('id="sort-order"', html)
        order_in_html = re.findall(r'<td dir="auto">([^<]+)</td>', html)
        # Default server order stays unchanged: worst first, ties in input order.
        self.assertEqual(order_in_html, ["worst", "neutral", "tie-first", "tie-second"])

        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")

        script = re.search(r"<script>(.*)</script>", html, re.DOTALL).group(1)
        row_matches = re.findall(
            r'<tr class="([^"]+)" data-order="(\d+)" data-delta="([^"]+)"><td dir="auto">([^<]+)</td>',
            html,
        )
        js_rows = [
            {"className": cls, "dataset": {"order": ord_i, "delta": delta}, "cells": [{"textContent": text}], "hidden": False}
            for cls, ord_i, delta, text in row_matches
        ]
        harness = f"""
let rows = {json.dumps(js_rows)};
const mockTbody = {{
  querySelectorAll: () => rows,
  appendChild: (el) => {{
    rows = rows.filter(r => r !== el);
    rows.push(el);
  }},
}};
const elements = {{
  "#result-filter": {{ value: "", addEventListener: () => {{}} }},
  "#sort-order": {{ value: "default", addEventListener: () => {{}} }},
  "#query-search": {{ value: "", addEventListener: () => {{}} }},
  "#reset-filters": {{ addEventListener: () => {{}} }},
  "#no-matches": {{ hidden: true }},
  "#queries": mockTbody,
  "#dark-mode": {{ setAttribute: () => {{}}, addEventListener: () => {{}} }},
}};
global.document = {{
  documentElement: {{ classList: {{ toggle: () => {{}} }} }},
  querySelector: (sel) => elements[sel],
  querySelectorAll: (sel) => (sel === "#queries tr" ? rows : []),
}};
{script}
function namesFor(mode) {{
  elements["#sort-order"].value = mode;
  applySort();
  return rows.map(r => r.cells[0].textContent);
}}
console.log(JSON.stringify({{
  def: namesFor("default"),
  desc: namesFor("delta-desc"),
  asc: namesFor("delta-asc"),
  backToDef: namesFor("default"),
}}));
"""
        proc = subprocess.run([node, "-e", harness], check=True, capture_output=True, text=True)
        res = json.loads(proc.stdout)
        self.assertEqual(res["def"], ["worst", "neutral", "tie-first", "tie-second"])
        self.assertEqual(res["desc"], ["tie-first", "tie-second", "neutral", "worst"])
        self.assertEqual(res["asc"], ["worst", "neutral", "tie-first", "tie-second"])
        self.assertEqual(res["backToDef"], ["worst", "neutral", "tie-first", "tie-second"])
