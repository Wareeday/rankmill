from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.check_release_version import check_release_version, main


class ReleaseVersionTests(unittest.TestCase):
    def _write_pyproject(self, root: Path, version: str) -> Path:
        path = root / "pyproject.toml"
        path.write_text(f'[project]\nname = "rankmill"\nversion = "{version}"\n', encoding="utf-8")
        return path

    def test_matching_tag_and_package_version_succeeds(self):
        with TemporaryDirectory() as tmp:
            pyproject = self._write_pyproject(Path(tmp), "0.2.0")
            self.assertEqual(check_release_version("v0.2.0", pyproject), "0.2.0")
            self.assertEqual(check_release_version("0.2.0", pyproject), "0.2.0")

    def test_mismatched_tag_and_package_version_raises_naming_both(self):
        with TemporaryDirectory() as tmp:
            pyproject = self._write_pyproject(Path(tmp), "0.2.0")
            with self.assertRaisesRegex(ValueError, r"v0\.3\.0.*0\.2\.0"):
                check_release_version("v0.3.0", pyproject)

    def test_cli_checks_repo_pyproject(self):
        # Matching current repo version succeeds; mismatched exits non-zero.
        self.assertEqual(main(["v0.2.0"]), 0)
        self.assertEqual(main(["v9.9.9"]), 1)
