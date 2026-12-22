import unittest
from dataclasses import replace

from math_swarm_eval.analysis import analyze, contrast, diversity
from math_swarm_eval.plan import Config


def group(name, problem, solved, trial=1):
    return {"problem": problem, "trial": trial, "arm": name, "solved": solved,
            "reported_tokens": {"input_tokens": 200, "output_tokens": 80},
            "requests_missing_usage": 0, "requests_over_limit": 0,
            "outcomes": {"verified" if solved else "rejected": 1},
            "wall_seconds": 10, "judging_seconds": 0.5, "diversity": {},
            "refinement_eligible": True}


class AnalysisTest(unittest.TestCase):
    def setUp(self):
        self.config = Config("test", 0.6, 100, 4, 1, 2, paired=True, exclusive_gpus=2)
        self.groups = [group(arm, n, n == 1 or arm == "B3b")
                       for n in [1, 2] for arm in ["B2", "B3a", "B3b"]]
        for row in self.groups[:3]:
            row["refinement_eligible"] = False

    def test_overall_and_conditional_effects(self):
        report = analyze(self.config, self.groups, self.groups[:1], 4)
        comparison = report["comparisons"][report["primary"]]
        self.assertEqual(comparison["all"]["solve_rate_difference"], 0.5)
        self.assertEqual(comparison["all"]["both"], 1)
        self.assertEqual(comparison["after_initial_failure"]["solve_rate_difference"], 1)
        self.assertEqual(report["physical_run"]["input_tokens"], 200)
        private = report["logical_costs"]["B3a"]
        self.assertEqual(private["per_solve"]["input_tokens"], 400)
        self.assertAlmostEqual(private["allocated_gpu_hours"], 40 / 3600)
        self.assertEqual(private["summed_judging_seconds"], 1.0)

    def test_clustering_keeps_repeated_trials_together(self):
        pairs = [(group("B3b", n, n == 1, t), group("B3a", n, n == 2, t))
                 for n in (1, 2) for t in (1, 2, 3)]
        result = contrast(pairs, 19)
        self.assertIsNone(result["exact_mcnemar_p"])
        self.assertEqual(result["cluster_bootstrap_95"], [-1, 1])
        self.assertEqual(result, contrast(pairs, 19))
        self.assertEqual(result["pairs"], 6)
        self.assertEqual(result["problems"], 2)

    def test_exact_paired_test_and_empty_comparison(self):
        pairs = [(group("B3b", n, True), group("B3a", n, False)) for n in range(6)]
        self.assertEqual(contrast(pairs, 4)["exact_mcnemar_p"], 0.03125)
        self.assertIsNone(contrast([], 4)["solve_rate_difference"])
        self.assertIsNone(contrast(pairs, 4)["cluster_bootstrap_95"])

    def test_invalid_trial_excluded_together_and_unknown_cost_preserved(self):
        self.groups[0]["outcomes"] = {"verifier_timeout": 1}
        self.groups[3]["requests_missing_usage"] = 1
        report = analyze(replace(self.config, exclusive_gpus=None), self.groups, self.groups, 5)
        self.assertEqual(report["excluded_problem_trials"], 1)
        self.assertEqual(report["comparisons"]["B3b-B3a"]["all"]["pairs"], 1)
        self.assertIsNone(report["physical_run"]["input_tokens"])
        self.assertIsNone(report["logical_costs"]["B2"]["output_tokens"])
        self.assertIsNone(report["logical_costs"]["B3a"]["per_solve"]["output_tokens"])
        self.assertIsNone(report["physical_run"]["allocated_gpu_hours"])
        self.groups[4]["requests_over_limit"] = 1
        self.assertEqual(analyze(self.config, self.groups, [], 5)["logical_costs"], {})

    def test_invalid_inputs(self):
        for value in (0, True, -1):
            with self.assertRaises(ValueError):
                replace(self.config, exclusive_gpus=value)
        for rows in (self.groups[:-1], self.groups + self.groups[:1]):
            with self.assertRaises(ValueError):
                analyze(self.config, rows, [], 5)

    def test_repetition_excludes_empty_outputs(self):
        initial = [{"answer": "rfl"}, {"answer": "exact h"}]
        extra = [{"answer": "```lean\nrfl\n```"}, {"answer": "rfl"}]
        result = diversity(initial, extra)
        self.assertEqual(result["identical_continuations"], 1)
        self.assertEqual(result["matching_initial_body"], 2)
        self.assertEqual(diversity(initial, [{}, {}])["identical_continuations"], 0)
        self.assertEqual(diversity(initial, [])["continuation_bodies"], 0)
