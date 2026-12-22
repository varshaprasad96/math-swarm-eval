import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

from math_swarm_eval.lemmas import Fact, compose
from math_swarm_eval.plan import Config, SMOKE, challenges, manifest, subgoals
from math_swarm_eval.runner import run
from math_swarm_eval.verify import Verdict

CONFIG = Config.load(Path("lemmas.toml"))
TARGET = SMOKE[1]
KNOWN = "have fact_1 : p := by\n  exact h.1\nhave fact_2 : q := by\n  exact h.2\nexact ⟨fact_2, fact_1⟩"


class LemmaTest(unittest.TestCase):
    def test_fixed_helper_statements_and_budget(self):
        first, second = subgoals(TARGET)
        self.assertEqual(first.source, "theorem swap_demo_part_1 (p q : Prop) (h : p ∧ q) : p := by sorry")
        self.assertTrue(second.source.endswith("(h : p ∧ q) : q := by sorry"))
        self.assertEqual(challenges(CONFIG, (TARGET,)), (TARGET, first, second))
        with self.assertRaises(ValueError):
            subgoals(replace(TARGET, source=TARGET.source.replace("q ∧ p", "True")))
        with self.assertRaises(ValueError):
            replace(CONFIG, ablations=True)
        plan = manifest(CONFIG, (TARGET,))
        self.assertFalse(plan["paired"]["stop_after_initial_success"])
        self.assertEqual(plan["paired"]["max_physical_calls"], 6)
        self.assertEqual(plan["subgoals"][TARGET.name][first.name], first.sha256)

    def test_invalid_body_cannot_be_replaced_by_supplied_proofs(self):
        facts = (Fact(1, "p", "exact h.1", "resp"),)
        self.assertEqual(compose("", facts), "")
        self.assertEqual(compose("prose ```lean\nsimp\n```", facts), "")

    def simulate(self, helper_verdicts, accept_target=True, smoke_ok=True):
        gateway = Mock(base_url="http://localhost/v1", timeout=1)
        verifier = Mock()
        verifier.provenance.return_value = {}
        checked = []
        ids = iter(range(1, 20))

        def post(route, request):
            if route == "conversations":
                return {"id": str(next(ids))}
            prompt = request["input"]
            text = "exact ⟨fact_2, fact_1⟩"
            for i in (1, 2):
                if f"theorem swap_demo_part_{i}" in prompt:
                    text = f"exact h.{i}"
            return {"id": "resp_" + request["conversation"], "status": "completed",
                    "output": [{"role": "assistant", "type": "message",
                                "content": [{"type": "output_text", "text": text}]}],
                    "usage": {"input_tokens": 100, "output_tokens": 30}}

        def check(problem, answer):
            if not checked:
                self.assertEqual((problem, answer), (TARGET, KNOWN))
                checked.append("smoke")
                return Verdict("verified" if smoke_ok else "rejected", "")
            if problem != TARGET:
                i = int(problem.name[-1])
                self.assertEqual(answer, f"exact h.{i}")
                return Verdict(helper_verdicts[i-1], "private failure")
            checked.append(answer)
            return Verdict("verified" if accept_target and answer == KNOWN else "rejected", "")

        gateway.post.side_effect = post
        verifier.check.side_effect = check
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "results"
            if not smoke_ok:
                with self.assertRaises(RuntimeError):
                    run(CONFIG, (TARGET,), gateway, verifier, out, "v1", 1)
                gateway.post.assert_not_called()
                return
            run(CONFIG, (TARGET,), gateway, verifier, out, "v1", 1)
            verifier.preflight.assert_called_once_with(challenges(CONFIG, (TARGET,)))
            rows = [json.loads(line) for line in (out / "attempts.jsonl").read_text().splitlines()]
            return rows, json.loads((out / "summary.json").read_text()), checked[1:]

    def test_composition_and_worker_visibility(self):
        rows, report, checked = self.simulate(["verified", "verified"])
        self.assertEqual(len(rows), 6)
        self.assertEqual(checked.count(KNOWN), 2)
        self.assertEqual(report["arms"]["L1"]["solved"], 1)
        self.assertEqual(report["arms"]["L0"]["solved"], 0)
        self.assertEqual(report["arms"]["L0"]["outcomes"]["lemma_verified"], 2)
        self.assertEqual(report["paired_analysis"]["primary"], "L1-L0")
        for row in rows[2:]:
            expected = [1, 2] if row["arm"] == "L1" else [row["worker"]]
            self.assertEqual([f["worker"] for f in row["supplied_facts"]], expected)
            self.assertEqual(row["initial_workers"], expected)
            self.assertNotIn("exact h.", row["request"]["input"])
            self.assertIn(row["assembled_answer"], checked)

    def test_failed_helper_stays_private_and_helper_success_never_solves_target(self):
        rows, report, checked = self.simulate(["verified", "rejected"], accept_target=False)
        self.assertTrue(all(not a["solved"] for a in report["arms"].values()))
        self.assertTrue(all("exact h.2" not in proof for proof in checked))
        for row in rows[2:]:
            self.assertNotIn("have fact_2", row["request"]["input"])
            self.assertNotIn("private failure", row["request"]["input"])

    def test_infrastructure_failure_stops_both_conditions(self):
        rows, report, _ = self.simulate(["verified", "verifier_timeout"])
        self.assertEqual(len(rows), 2)
        self.assertEqual(report["paired_analysis"]["excluded_problem_trials"], 1)
        self.simulate(["verified", "verified"], smoke_ok=False)
