import argparse
import contextlib
import io
import shutil
import subprocess
import unittest
from unittest.mock import patch

from rankmill.__main__ import _build_parser, main
from rankmill.completion import SHELLS, completion_script

BASH = shutil.which("bash")


def subcommands(parser):
    action = next(
        a for a in parser._actions if isinstance(a, argparse._SubParsersAction)
    )
    return action.choices


def run_bash(script, *args):
    return subprocess.run(
        [BASH, *args], input=script.encode(), capture_output=True, check=True
    ).stdout.decode()


class CompletionTest(unittest.TestCase):
    def test_every_command_and_option_is_in_each_script(self):
        parser = _build_parser()
        for shell in SHELLS:
            script = completion_script(parser, shell)
            for name, sub in [("", parser), *subcommands(parser).items()]:
                with self.subTest(shell=shell, command=name):
                    self.assertIn(name, script)
                    for action in sub._actions:
                        for flag in action.option_strings:
                            if shell != "fish":
                                self.assertIn(flag, script)
                                continue
                            kind = "-l" if flag.startswith("--") else "-s"
                            self.assertIn(f"{kind} {flag.lstrip('-')}", script)

    def test_command_prints_the_script(self):
        for shell in SHELLS:
            output = io.StringIO()
            with patch("sys.argv", ["rankmill", "completion", shell]):
                with contextlib.redirect_stdout(output):
                    main()
            self.assertEqual(
                output.getvalue(), completion_script(_build_parser(), shell)
            )

    @unittest.skipUnless(BASH, "bash is not installed")
    def test_bash_syntax(self):
        run_bash(completion_script(_build_parser(), "bash"), "-n")

    @unittest.skipUnless(BASH, "bash is not installed")
    def test_bash_completes_words(self):
        cases = {
            ("ov",): ["overnight"],
            ("--vers",): ["--version"],
            ("tune", "--tri"): ["--trials"],
            ("overnight", "data", "--low"): ["--low-memory"],
            ("completion", "z"): ["zsh"],
            ("tune", "--out", ""): [],
        }
        script = completion_script(_build_parser(), "bash")
        for words, expected in cases.items():
            with self.subTest(words=words):
                line = " ".join(f"'{word}'" for word in ("rankmill", *words))
                call = (
                    f"COMP_WORDS=({line}); COMP_CWORD={len(words)}; _rankmill\n"
                    'for reply in "${COMPREPLY[@]}"; do echo "$reply"; done\n'
                )
                self.assertEqual(run_bash(script + call).split(), expected)


if __name__ == "__main__":
    unittest.main()
