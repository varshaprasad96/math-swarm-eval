import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from math_swarm_eval.plan import SMOKE
from math_swarm_eval.verify import TEMPLATE_FILES, Verifier, tactics


class VerifyTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.verifier = Verifier(Path(tmp.name))
        for name in TEMPLATE_FILES:
            (self.verifier.template / name).touch()

    def test_extract(self):
        self.assertEqual(tactics("```lean4\n  rfl\n```"), "rfl")
        self.assertEqual(tactics("```\nrfl\n```\n```\nrfl\n```"), "")
        self.assertEqual(self.verifier.check(SMOKE[0], "").status, "invalid_format")

    def test_challenge_is_fixed_and_builds_are_disposable(self):
        roots = []

        def inspect(root, args, timeout):
            roots.append(root)
            self.assertEqual(args, ["comparator"])
            config = json.loads((root / "comparator.json").read_text())
            self.assertEqual(config["theorem_names"], ["add_zero_demo"])
            self.assertNotIn("sorryAx", config["permitted_axioms"])
            self.assertEqual((root / "Challenge.lean").read_text().strip(), SMOKE[0].source)
            self.assertEqual((root / "Solution.lean").read_text(), SMOKE[0].prefix + "\n  rfl\n")
            return 0, ""

        with patch("math_swarm_eval.verify._lake", inspect):
            for _ in range(2):
                self.assertEqual(self.verifier.check(SMOKE[0], "rfl").status, "verified")
        self.assertNotEqual(*roots)
        self.assertFalse(any(p.exists() for p in roots))

    @patch("math_swarm_eval.verify._lake")
    def test_distinguish_judgment_from_infrastructure(self, lake):
        for code, expected in [(1, "rejected"), (2, "verifier_error"), (-9, "verifier_error")]:
            lake.return_value = code, "diagnostic"
            self.assertEqual(self.verifier.check(SMOKE[0], "sorry").status, expected)
        lake.side_effect = subprocess.TimeoutExpired(["lake"], 1)
        self.assertEqual(self.verifier.check(SMOKE[0], "rfl").status, "verifier_timeout")

    @patch("math_swarm_eval.verify._lake", return_value=(0, ""))
    def test_fail_closed_when_sorry_is_accepted(self, lake):
        with self.assertRaises(RuntimeError):
            self.verifier.preflight(SMOKE)
        self.assertEqual(lake.call_count, 2)
