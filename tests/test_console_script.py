from importlib import metadata
import os
import re
import shutil
import subprocess
import sysconfig
from tempfile import TemporaryDirectory
import unittest


class ConsoleScriptTests(unittest.TestCase):
    """Run the installed `rankmill` command, not `python -m rankmill`."""

    def setUp(self):
        try:
            metadata.distribution("rankmill")
        except metadata.PackageNotFoundError:
            self.skipTest("rankmill is not installed; run: python -m pip install .")
        self.script = shutil.which(
            "rankmill", path=sysconfig.get_path("scripts")
        ) or shutil.which("rankmill")
        self.assertIsNotNone(
            self.script, "rankmill is installed but has no console script"
        )

    def help_output(self, *args):
        # Run outside the checkout so the source tree cannot hide a broken install.
        with TemporaryDirectory() as folder:
            result = subprocess.run(
                [self.script, *args, "--help"],
                cwd=folder,
                env={**os.environ, "PYTHON_COLORS": "0"},
                capture_output=True,
                text=True,
                timeout=60,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def test_help_for_main_command_and_every_subcommand(self):
        main_help = self.help_output()
        self.assertIn("usage: rankmill", main_help)
        choices = re.search(r"\{([\w,-]+)\}", main_help)
        self.assertIsNotNone(choices, f"no subcommand list in:\n{main_help}")
        for command in choices.group(1).split(","):
            with self.subTest(command=command):
                # Windows shows the program name with its .exe suffix.
                self.assertRegex(
                    self.help_output(command),
                    rf"(?i)usage: rankmill(\.exe)? {command}\b",
                )


if __name__ == "__main__":
    unittest.main()
