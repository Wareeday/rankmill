import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from zipfile import ZipFile

from rankmill.data import FILES, download


class FakeResponse:
    """Stand-in for urlopen's response: context manager with chunked read()."""

    def __init__(self, payload, *, headers=None):
        self.payload = payload
        self.headers = headers or {}
        self.offset = 0
        self.read_sizes = []

    def read(self, size=-1):
        self.read_sizes.append(size)
        if self.offset >= len(self.payload):
            return b""
        if size is None or size < 0:
            chunk = self.payload[self.offset :]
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

    def test_download_streams_in_chunks(self):
        payload = make_zip(self.root)
        response = FakeResponse(payload)
        with mock.patch.multiple(
            "rankmill.data",
            urlopen=mock.Mock(return_value=response),
            SHA256=hashlib.sha256(payload).hexdigest(),
            DOWNLOAD_CHUNK_SIZE=64,
        ):
            download(self.target)
        self.assertTrue(self.target.is_dir())
        self.assertTrue(all(size == 64 for size in response.read_sizes))
        self.assertGreater(len(response.read_sizes), 2)

    def test_oversized_download_stops_at_cap_and_leaves_no_folder(self):
        payload = b"x" * 1024
        response = FakeResponse(payload)
        with mock.patch.multiple(
            "rankmill.data",
            urlopen=mock.Mock(return_value=response),
            MAX_DOWNLOAD_BYTES=100,
            DOWNLOAD_CHUNK_SIZE=32,
        ):
            with self.assertRaisesRegex(ValueError, "size limit"):
                download(self.target)
        self.assertFalse(self.target.exists())
        self.assertLess(response.offset, len(payload))
        self.assertEqual([p.name for p in self.root.iterdir()], [])

    def test_oversized_content_length_rejected_before_reading(self):
        response = FakeResponse(b"x" * 1024, headers={"Content-Length": "999999999"})
        with mock.patch.multiple(
            "rankmill.data",
            urlopen=mock.Mock(return_value=response),
            MAX_DOWNLOAD_BYTES=100,
        ):
            with self.assertRaisesRegex(ValueError, "size limit"):
                download(self.target)
        self.assertEqual(response.read_sizes, [])
        self.assertFalse(self.target.exists())
