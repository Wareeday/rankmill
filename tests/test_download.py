import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from zipfile import ZipFile

from rankmill.data import FILES, download


class FakeResponse:
    """Stand-in for urlopen's response: context manager supporting chunked read(size)."""

    def __init__(self, payload):
        self.payload = payload
        self.offset = 0
        self.read_sizes = []

    def read(self, size=-1):
        self.read_sizes.append(size)
        if size is None or size < 0:
            chunk = self.payload[self.offset:]
            self.offset = len(self.payload)
            return chunk
        chunk = self.payload[self.offset : self.offset + size]
        self.offset += len(chunk)
        return chunk

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def make_zip(root: Path) -> bytes:
    path = root / "scifact.zip"
    with ZipFile(path, "w") as archive:
        for name in FILES:
            archive.writestr("scifact/" + name, f"content of {name}")
    return path.read_bytes()


class DownloadTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.target = self.root / "scifact"

    def _patched(self, payload, digest=None):
        # Patch the opener and the expected checksum: no network access,
        # and the fake archive is "the" SciFact zip for the test.
        return mock.patch.multiple(
            "rankmill.data",
            urlopen=mock.Mock(return_value=FakeResponse(payload)),
            SHA256=digest or hashlib.sha256(payload).hexdigest(),
        )

    def test_matching_checksum_extracts_the_four_files(self):
        payload = make_zip(self.root)
        with self._patched(payload):
            download(self.target)
        self.assertTrue(self.target.is_dir())
        for name in FILES:
            self.assertEqual(
                (self.target / name).read_text(), f"content of {name}"
            )

    def test_checksum_mismatch_leaves_no_dataset_folder(self):
        payload = make_zip(self.root)
        with self._patched(payload, digest="0" * 64):
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                download(self.target)
        self.assertFalse(self.target.exists())
        # Nothing half extracted next to the target either.
        self.assertEqual(
            [p.name for p in self.root.iterdir() if p.name != "scifact.zip"], []
        )

    def test_existing_complete_dataset_is_kept_without_fetching(self):
        for name in FILES:
            path = self.target / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"local {name}", encoding="utf-8")
        with mock.patch("rankmill.data.urlopen") as opener:
            download(self.target)
        opener.assert_not_called()
        for name in FILES:
            self.assertEqual((self.target / name).read_text(encoding="utf-8"), f"local {name}")

    def test_existing_empty_or_incomplete_folder_is_rejected_without_fetching(self):
        self.target.mkdir()
        for existing in ((), ("corpus.jsonl",)):
            with self.subTest(existing=existing):
                for name in existing:
                    (self.target / name).write_text("keep this", encoding="utf-8")
                with mock.patch("rankmill.data.urlopen") as opener:
                    with self.assertRaises(ValueError) as error:
                        download(self.target)
                opener.assert_not_called()
                self.assertIn(str(self.target), str(error.exception))
                self.assertIn("missing dataset files", str(error.exception))
                self.assertIn("qrels/train.tsv", str(error.exception))
                self.assertEqual(sorted(path.name for path in self.target.iterdir()), list(existing))

    def test_existing_file_is_rejected_without_fetching(self):
        self.target.write_text("keep this", encoding="utf-8")
        with mock.patch("rankmill.data.urlopen") as opener:
            with self.assertRaises(ValueError) as error:
                download(self.target)
        opener.assert_not_called()
        self.assertIn(str(self.target), str(error.exception))
        self.assertIn("not a directory", str(error.exception))
        self.assertEqual(self.target.read_text(encoding="utf-8"), "keep this")

    def test_download_streams_archive_in_bounded_chunks(self):
        zip_path = self.root / "scifact.zip"
        with ZipFile(zip_path, "w") as archive:
            for name in FILES:
                archive.writestr("scifact/" + name, f"content of {name}")
            archive.writestr("scifact/padding.bin", b"x" * (140 * 1024))
        large_payload = zip_path.read_bytes()
        fake = FakeResponse(large_payload)
        with mock.patch.multiple(
            "rankmill.data",
            urlopen=mock.Mock(return_value=fake),
            SHA256=hashlib.sha256(large_payload).hexdigest(),
        ):
            download(self.target)
        self.assertGreaterEqual(len(fake.read_sizes), 3)
        self.assertTrue(all(size == 64 * 1024 for size in fake.read_sizes))
        self.assertTrue(self.target.is_dir())
