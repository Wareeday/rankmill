"""Read an atomic progress snapshot without waiting on the overnight writer."""

import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from rankmill._night_compat import PRE_PROGRESS_ENGINE
from rankmill.night import overnight


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "examples/tiny-offline"


def progress(out):
    return subprocess.run(
        [sys.executable, "-m", "rankmill", "progress", "--out", str(out)],
        cwd=ROOT, capture_output=True, text=True, timeout=10,
    )


class ProgressTests(unittest.TestCase):
    def test_missing_snapshot_has_an_actionable_error(self):
        with tempfile.TemporaryDirectory() as temp:
            result = progress(Path(temp))
            self.assertEqual(result.returncode, 2)
            self.assertIn("no overnight progress snapshot", result.stderr)
            self.assertIn("progress.json", result.stderr)

    def test_reader_works_while_writer_has_exclusive_lock_and_after_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            reads = []

            def observe(*args, **kwargs):
                result = progress(out)
                self.assertEqual(result.returncode, 0, result.stderr)
                reads.append(json.loads(result.stdout))

            with patch("rankmill.night.compare_run", side_effect=observe):
                overnight(DATA, out, 1, 2, 42)
            self.assertEqual(reads[0]["completed_trials"], 2)

            # A same-engine resume restores the progress snapshot.
            (out / "progress.json").unlink()
            with patch("rankmill.night.compare_run", side_effect=observe):
                overnight(DATA, out, 1, 3, 42)
            self.assertEqual(reads[1]["completed_trials"], 3)

            history = json.loads((out / "history.json").read_text(encoding="utf-8"))
            leader = max(history["trials"], key=lambda item: item["ndcg"])
            self.assertEqual(reads[1]["best_trial"], leader["trial"])
            self.assertEqual(reads[1]["training_ndcg_at_10"], leader["ndcg"])
            self.assertEqual(reads[1]["training_recall_at_10"], leader["recall"])

    def test_pre_normalization_checkpoint_cannot_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            with patch("rankmill.night.compare_run"):
                overnight(DATA, out, 1, 2, 42)

            # The historical compatibility bridge must not mix scores from
            # before NFC tokenization with scores from this engine.
            with closing(sqlite3.connect(out / "night.sqlite")) as db, db:
                saved = json.loads(db.execute("SELECT metadata FROM settings").fetchone()[0])
                current_engine = saved["engine"]
                saved["engine"] = PRE_PROGRESS_ENGINE
                db.execute("UPDATE settings SET metadata=?", (json.dumps(saved),))
            with self.assertRaisesRegex(ValueError, "fresh output directory"):
                overnight(DATA, out, 1, 3, 42)

            # Exercise the historical, exact-ID bridge without changing the
            # checkpoint hash or the production allow-list.
            with patch("rankmill.night.PROGRESS_ENGINE", current_engine), \
                    patch("rankmill.night.compare_run"):
                overnight(DATA, out, 1, 3, 42)
            with closing(sqlite3.connect(out / "night.sqlite")) as db:
                self.assertEqual(
                    json.loads(db.execute("SELECT metadata FROM settings").fetchone()[0]),
                    saved,
                )
