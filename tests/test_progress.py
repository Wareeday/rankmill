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

from rankmill._night_compat import PROGRESS_PREDECESSORS
from rankmill.night import checkpoint, overnight


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "examples/tiny-offline"


def progress(out):
    return subprocess.run(
        [sys.executable, "-m", "rankmill", "progress", "--out", str(out)],
        cwd=ROOT, capture_output=True, text=True, timeout=10,
    )


class ProgressTests(unittest.TestCase):
    def test_resume_before_duplicate_key_validation_with_lf_and_crlf(self):
        # Source bytes determine the engine ID, independently of the host OS.
        read_bytes = Path.read_bytes
        for newline, previous in (
            (b"\n", "f53b3e840646d2792a17ddffa773f9f3d6c3a7b3e8ac653280144fbda3fea32f"),
            (b"\r\n", "624d9d0268c0921b42e1c4fadabf9ba107bc49496171d6e68ad9c1fc89343479"),
        ):
            def source_bytes(path):
                return read_bytes(path).replace(b"\r\n", b"\n").replace(b"\n", newline)

            with (
                self.subTest(newline=newline),
                patch.object(Path, "read_bytes", source_bytes),
                patch("rankmill.night.fingerprint", return_value="fixture"),
                closing(sqlite3.connect(":memory:")) as db,
            ):
                saved = dict(dataset="fixture", seed=42, engine=previous)
                db.execute("CREATE TABLE settings (metadata TEXT)")
                db.execute("INSERT INTO settings VALUES (?)", (json.dumps(saved),))
                db.commit()
                self.assertEqual(checkpoint(db, DATA, 42), {**saved, "trials": []})
                for seed, low in ((43, False), (42, True)):
                    with self.assertRaisesRegex(ValueError, "fresh output directory"):
                        checkpoint(db, DATA, seed, low_memory=low)
                    db.rollback()
                with patch("rankmill.night.engine_id", return_value="changed"):
                    with self.assertRaisesRegex(ValueError, "fresh output directory"):
                        checkpoint(db, DATA, 42)
                db.rollback()
                with patch("rankmill.night.fingerprint", return_value="changed"):
                    with self.assertRaisesRegex(ValueError, "fresh output directory"):
                        checkpoint(db, DATA, 42)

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

            # Simulate a checkpoint written by the previous revision.
            with closing(sqlite3.connect(out / "night.sqlite")) as db, db:
                saved = json.loads(db.execute("SELECT metadata FROM settings").fetchone()[0])
                saved["engine"] = PROGRESS_PREDECESSORS[saved["engine"]][-1]
                db.execute("UPDATE settings SET metadata=?", (json.dumps(saved),))
            (out / "progress.json").unlink()
            with patch("rankmill.night.compare_run", side_effect=observe):
                overnight(DATA, out, 1, 3, 42)
            self.assertEqual(reads[1]["completed_trials"], 3)

            history = json.loads((out / "history.json").read_text(encoding="utf-8"))
            leader = max(history["trials"], key=lambda item: item["ndcg"])
            self.assertEqual(reads[1]["best_trial"], leader["trial"])
            self.assertEqual(reads[1]["training_ndcg_at_10"], leader["ndcg"])
            self.assertEqual(reads[1]["training_recall_at_10"], leader["recall"])
