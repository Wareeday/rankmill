from pathlib import Path
import unittest


class CiWorkflowTests(unittest.TestCase):
    def test_checks_workflow_covers_linux_macos_and_windows(self):
        workflow = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "checks.yml"
        text = workflow.read_text(encoding="utf-8")
        self.assertIn("runs-on: ${{ matrix.os }}", text)
        for runner in ("ubuntu-latest", "macos-latest", "windows-latest"):
            self.assertIn(runner, text)
        self.assertIn("push", text)
        self.assertIn("pull_request", text)
