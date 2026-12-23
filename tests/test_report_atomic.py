import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

from rankmill.report import render


class ReportAtomicSymlinkTests(unittest.TestCase):
    def _sample(self):
        run = {
            "seed": 7,
            "best": {"k1": 1.2},
            "trials": [
                {
                    "trial": 1,
                    "kept": True,
                    "ndcg": 0.6,
                    "recall": 0.9,
                    "seconds": 0.12,
                }
            ],
        }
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
        queries = {"q1": {"text": "test query"}}
        return run, summary, rows, queries

    def test_failed_generation_leaves_symlink_target_unchanged(self):
        run, summary, rows, _ = self._sample()
        sentinel_bytes = b"<!doctype html><title>Previous Report</title>\n"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            target_dir = root / "targets"
            target_dir.mkdir()
            sentinel = target_dir / "sentinel.html"
            sentinel.write_bytes(sentinel_bytes)

            out = root / "out"
            out.mkdir()
            link = out / "report.html"
            link.symlink_to(sentinel)

            # Force report generation to fail (missing query id) before install.
            with self.assertRaises(KeyError):
                render(out, run, summary, rows, {})

            self.assertTrue(link.is_symlink())
            self.assertEqual(link.resolve(), sentinel.resolve())
            self.assertEqual(sentinel.read_bytes(), sentinel_bytes)
            self.assertEqual(list(out.glob("*.tmp")), [])
            self.assertEqual(list(target_dir.glob("*.tmp")), [])

    def test_failed_temp_write_leaves_symlink_target_unchanged_and_cleans_up(self):
        run, summary, rows, queries = self._sample()
        sentinel_bytes = b"<!doctype html><title>Keep Me Intact</title>\n"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            target_dir = root / "targets"
            target_dir.mkdir()
            sentinel = target_dir / "sentinel.html"
            sentinel.write_bytes(sentinel_bytes)

            out = root / "out"
            out.mkdir()
            link = out / "report.html"
            link.symlink_to(sentinel)

            real_fdopen = os.fdopen

            class FailingStream:
                def __init__(self, inner):
                    self._inner = inner

                def __enter__(self):
                    self._inner.__enter__()
                    return self

                def __exit__(self, *args):
                    return self._inner.__exit__(*args)

                def write(self, data):
                    self._inner.write(data[:16])
                    raise OSError("simulated disk full")

            with mock.patch(
                "rankmill.report.os.fdopen",
                side_effect=lambda fd, *a, **kw: FailingStream(
                    real_fdopen(fd, *a, **kw)
                ),
            ):
                with self.assertRaises(OSError):
                    render(out, run, summary, rows, queries)

            self.assertTrue(link.is_symlink())
            self.assertEqual(link.resolve(), sentinel.resolve())
            self.assertEqual(sentinel.read_bytes(), sentinel_bytes)
            self.assertEqual(list(out.glob("*.tmp")), [])
            self.assertEqual(list(target_dir.glob("*.tmp")), [])

    def test_successful_render_replaces_target_through_preserved_symlink(self):
        run, summary, rows, queries = self._sample()
        sentinel_bytes = b"<!doctype html><title>Old Report</title>\n"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            target_dir = root / "targets"
            target_dir.mkdir()
            sentinel = target_dir / "sentinel.html"
            sentinel.write_bytes(sentinel_bytes)

            out = root / "out"
            out.mkdir()
            link = out / "report.html"
            link.symlink_to(os.path.relpath(sentinel, out))
            original_link_target = os.readlink(link)

            render(out, run, summary, rows, queries)

            self.assertTrue(link.is_symlink())
            self.assertEqual(os.readlink(link), original_link_target)
            self.assertEqual(link.resolve(), sentinel.resolve())
            updated = sentinel.read_text(encoding="utf-8")
            self.assertIn("Rankmill · Evaluation", updated)
            self.assertIn("test query", updated)
            self.assertNotIn("Old Report", updated)
            self.assertEqual(list(out.glob("*.tmp")), [])
            self.assertEqual(list(target_dir.glob("*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
