"""Read an atomic progress snapshot without waiting on the overnight writer."""

import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from rankmill._night_compat import PRE_PROGRESS_ENGINE, PRE_STATE_ENGINE
from rankmill.night import overnight


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "examples/tiny-offline"


def progress(out):
    return subprocess.run(
        [sys.executable, "-m", "rankmill", "progress", "--out", str(out)],
        cwd=ROOT, capture_output=True, text=True, timeout=10,
    )


class ProgressTests(unittest.TestCase):
    def test_progress_shows_age_without_rewriting_an_old_snapshot(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            snapshot = out / "progress.json"
            old = datetime.now(timezone.utc) - timedelta(days=2)
            saved = {"state": "running", "updated_at": old.isoformat(), "completed_trials": 2}
            snapshot.write_text(json.dumps(saved), encoding="utf-8")
            result = progress(out)
            self.assertEqual(result.returncode, 0, result.stderr)
            data = json.loads(result.stdout)
            self.assertEqual(data["state"], "running")
            self.assertGreaterEqual(data["age_seconds"], 2 * 86400)
            self.assertLess(data["age_seconds"], 3 * 86400)
            self.assertEqual(json.loads(snapshot.read_text(encoding="utf-8")), saved)
            self.assertFalse((out / "night.sqlite").exists())

    def test_legacy_snapshot_has_unknown_state_and_age(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            (out / "progress.json").write_text('{"completed_trials": 3}', encoding="utf-8")
            result = progress(out)
            self.assertEqual(result.returncode, 0, result.stderr)
            data = json.loads(result.stdout)
            self.assertEqual(data["completed_trials"], 3)
            self.assertEqual(data["state"], "unknown")
            self.assertIsNone(data["age_seconds"])

    def test_failed_final_evaluation_keeps_last_trial_and_can_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            snapshot = out / "progress.json"
            with patch("rankmill.night.compare_run", side_effect=ValueError("failed evaluation")):
                with self.assertRaisesRegex(ValueError, "failed evaluation"):
                    overnight(DATA, out, 1, 2, 42)
            failed = json.loads(snapshot.read_text(encoding="utf-8"))
            self.assertEqual(failed["state"], "failed")
            self.assertEqual(failed["completed_trials"], 2)
            self.assertIn("best_trial", failed)
            with patch("rankmill.night.Index", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    overnight(DATA, out, 1, 3, 42)
            interrupted = json.loads(snapshot.read_text(encoding="utf-8"))
            self.assertEqual(interrupted["state"], "failed")
            self.assertEqual(interrupted["completed_trials"], 2)
            self.assertEqual(interrupted["best_trial"], failed["best_trial"])
            with patch("rankmill.night.compare_run"):
                overnight(DATA, out, 1, 3, 42)
            finished = json.loads(snapshot.read_text(encoding="utf-8"))
            self.assertEqual(finished["state"], "finished")
            self.assertEqual(finished["completed_trials"], 3)

    def test_resume_from_before_state_preserves_checkpoint_identity(self):
        with tempfile.TemporaryDirectory() as temp, patch("rankmill.night.compare_run"):
            out = Path(temp)
            overnight(DATA, out, 1, 1, 42)
            with closing(sqlite3.connect(out / "night.sqlite")) as db, db:
                saved = json.loads(db.execute("SELECT metadata FROM settings").fetchone()[0])
                current_engine = saved["engine"]
                saved["engine"] = PRE_STATE_ENGINE
                db.execute("UPDATE settings SET metadata=?", (json.dumps(saved),))

            snapshot = out / "progress.json"
            before = snapshot.read_bytes()
            # Exercise this exact-ID bridge even after future engine revisions.
            with patch("rankmill.night.STATE_ENGINE", current_engine):
                with self.assertRaisesRegex(ValueError, "fresh output directory"):
                    overnight(DATA, out, 1, 2, 43)
                self.assertEqual(snapshot.read_bytes(), before)
                overnight(DATA, out, 1, 2, 42)
            finished = json.loads(snapshot.read_text(encoding="utf-8"))
            self.assertEqual(finished["completed_trials"], 2)
            with closing(sqlite3.connect(out / "night.sqlite")) as db:
                resumed = json.loads(db.execute("SELECT metadata FROM settings").fetchone()[0])
                self.assertEqual(resumed, saved)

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
            self.assertEqual(reads[0]["state"], "running")
            self.assertEqual(datetime.fromisoformat(reads[0]["updated_at"]).tzinfo, timezone.utc)
            result = progress(out)
            self.assertEqual(result.returncode, 0, result.stderr)
            finished = json.loads(result.stdout)
            self.assertEqual(finished["state"], "finished")
            self.assertGreaterEqual(finished["age_seconds"], 0)
            self.assertEqual(finished["best_trial"], reads[0]["best_trial"])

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
