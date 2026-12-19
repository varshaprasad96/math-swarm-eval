import unittest
from dataclasses import replace
from pathlib import Path

from math_swarm_eval.plan import Config, Problem, arms, manifest, problems


class PlanTest(unittest.TestCase):
    def setUp(self):
        self.config = Config.load(Path("baseline.toml"))

    def test_allocation(self):
        config = replace(self.config, attempts=16, max_parallel=2)
        single, serial, independent = arms(config)
        self.assertEqual(single.calls, 1)
        self.assertEqual((serial.workers, serial.turns), (1, 16))
        self.assertEqual((independent.workers, independent.turns), (16, 1))
        self.assertEqual(serial.calls, independent.calls)

    def test_budget_includes_trials_and_problems(self):
        suite = problems(None)
        config = replace(self.config, trials=3, attempts=4, max_output_tokens=100)
        plan = manifest(config, suite)
        self.assertEqual([a["max_output_tokens"] for a in plan["arms"]], [600, 2400, 2400])
        self.assertEqual(len(plan["problem_sha256"]), 2)
        self.assertEqual(suite[0].prefix + " sorry", suite[0].source)

    def test_bad_inputs(self):
        for invalid in ({"trials": True}, {"temperature": float("nan")}, {"attempts": 1},
                        {"max_parallel": -1}, {"model": ""}, {"max_output_tokens": 0}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                replace(self.config, **invalid)
        with self.assertRaises(ValueError):
            Problem("wrong", "theorem goal : True := by sorry")
        with self.assertRaises(ValueError):
            Problem("goal", "theorem goal : True := by trivial")
        with self.assertRaises(ValueError):
            problems(Path("missing-repo"))
