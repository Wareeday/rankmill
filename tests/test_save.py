import json
import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from rankmill.experiment import save, save_text


class SaveTests(unittest.TestCase):
    def test_rejects_symlink_without_modifying_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "target.json"
            target.write_text('{"old": true}\n', encoding="utf-8")
            link = root / "run.json"
            link.symlink_to(target)

            with self.assertRaisesRegex(ValueError, r"run\.json.*symlink"):
                save(link, {"new": True})

            self.assertTrue(link.is_symlink())
            self.assertEqual(
                json.loads(target.read_text(encoding="utf-8")), {"old": True}
            )

    def test_same_stem_outputs_do_not_share_temp_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sentinel = root / "a.tmp"
            sentinel.write_text("keep", encoding="utf-8")

            save(root / "a.json", {"a": 1})
            save(root / "a.txt", {"b": 2})

            self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")
            self.assertEqual(
                json.loads((root / "a.json").read_text(encoding="utf-8")),
                {"a": 1},
            )
            self.assertEqual(
                json.loads((root / "a.txt").read_text(encoding="utf-8")),
                {"b": 2},
            )
            leftovers = sorted(
                path.name for path in root.iterdir() if path.name.endswith(".tmp")
            )
            self.assertEqual(leftovers, ["a.tmp"])

    @unittest.skipIf(os.name != "posix", "POSIX permission bits only")
    def test_keeps_normal_output_permissions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mask = os.umask(0)
            os.umask(mask)

            new_file = root / "new.json"
            save(new_file, {"a": 1})
            self.assertEqual(
                stat.S_IMODE(new_file.stat().st_mode), 0o666 & ~mask
            )

            existing = root / "existing.json"
            existing.write_text("{}\n", encoding="utf-8")
            os.chmod(existing, 0o640)
            save(existing, {"b": 2})
            self.assertEqual(stat.S_IMODE(existing.stat().st_mode), 0o640)

    def test_does_not_touch_process_umask(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with mock.patch(
                "rankmill.experiment.os.umask",
                side_effect=AssertionError("save must not change the process umask"),
            ):
                save(root / "new.json", {"a": 1})
            self.assertEqual(
                json.loads((root / "new.json").read_text(encoding="utf-8")),
                {"a": 1},
            )

    @unittest.skipIf(os.name != "posix", "POSIX permission bits only")
    def test_new_output_inherits_creation_permissions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with mock.patch(
                "rankmill.experiment.os.chmod",
                side_effect=AssertionError(
                    "new outputs must keep the permissions the OS gave them"
                ),
            ):
                save(root / "new.json", {"a": 1})
            self.assertEqual(
                json.loads((root / "new.json").read_text(encoding="utf-8")),
                {"a": 1},
            )


    def test_save_text_rejects_symlink_without_modifying_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "target.py"
            target.write_text("old = True\n", encoding="utf-8")
            link = root / "best.py"
            link.symlink_to(target)

            with self.assertRaisesRegex(ValueError, r"best\.py.*symlink"):
                save_text(link, "new = True\n")

            self.assertTrue(link.is_symlink())
            self.assertEqual(target.read_text(encoding="utf-8"), "old = True\n")

    def test_save_text_ignores_symlinked_fixed_temp_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "target.py"
            target.write_text("old = True\n", encoding="utf-8")
            (root / "best.py.tmp").symlink_to(target)

            save_text(root / "best.py", "new = True\n")

            self.assertEqual(
                (root / "best.py").read_text(encoding="utf-8"), "new = True\n"
            )
            self.assertEqual(target.read_text(encoding="utf-8"), "old = True\n")


if __name__ == "__main__":
    unittest.main()
