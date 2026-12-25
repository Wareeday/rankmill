import contextlib
import io
from pathlib import Path
import re
import unittest
from unittest.mock import patch

from rankmill.__main__ import main


class ManPageTests(unittest.TestCase):
    def test_manual_covers_cli_commands_and_options(self):
        root = Path(__file__).resolve().parents[1]
        manual = (root / "docs/rankmill.1").read_text(encoding="utf-8")
        manual = manual.replace(r"\-", "-")

        help_text = self.cli_help()
        commands = re.search(r"\{([^{}\s]+)\}", help_text).group(1).split(",")
        sections = dict(re.findall(
            r"^\.SS (\w+)\n(.*?)(?=^\.S[SH] |\Z)",
            manual,
            flags=re.MULTILINE | re.DOTALL,
        ))
        self.assertCountEqual(sections, commands)

        global_options = re.search(r"^\.SH OPTIONS\n(.*?)^\.SH ", manual,
                                   flags=re.MULTILINE | re.DOTALL).group(1)
        self.assertEqual(self.flags(global_options), self.flags(help_text))
        for command in commands:
            with self.subTest(command=command):
                expected = self.flags(self.cli_help(command)) - {"--help"}
                self.assertEqual(self.flags(sections[command]), expected)

    def cli_help(self, *args):
        output = io.StringIO()
        with (
            patch("sys.argv", ["rankmill", *args, "--help"]),
            contextlib.redirect_stdout(output),
            self.assertRaises(SystemExit) as result,
        ):
            main()
        self.assertEqual(result.exception.code, 0)
        return output.getvalue()

    @staticmethod
    def flags(text):
        return set(re.findall(r"--[a-z][a-z-]*", text))
