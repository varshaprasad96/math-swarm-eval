import json
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

from math_swarm_eval.execution import INSTRUCTION, sample_seed
from math_swarm_eval.gateway import GatewayError
from math_swarm_eval.plan import Config, SMOKE, manifest
from math_swarm_eval.runner import run
from math_swarm_eval.verify import Verdict

CONFIG = Config.load(Path("paired.toml"))
PROBLEM = SMOKE[0]


class FakeGateway:
    base_url = "http://localhost/v1"
    timeout = 5

    def __init__(self, problem=PROBLEM):
        self.seeds = {sample_seed(37, problem, 1, i): i for i in range(1, 5)}
        self.ids = iter(range(1, 100))
        self.checked = []
        self.lock = threading.Lock()

    def post(self, route, data):
        if route == "conversations":
            with self.lock:
                return {"id": f"conversation_{next(self.ids)}"}
        slot = self.seeds[data["seed"]]
        if slot > 2 and not {"proof_1", "proof_2"}.issubset(self.checked):
            raise AssertionError("Generated a follow-up before both checks finished")
        return {
            "id": "resp_" + data["conversation"], "status": "completed",
            "output": [{"type": "message", "role": "assistant",
                        "content": [{"type": "output_text", "text": f"proof_{slot}"}]}],
            "usage": {"input_tokens": len(data["input"]), "output_tokens": 11},
        }

    def check(self, problem, answer):
        with self.lock:
            self.checked.append(answer)
        return Verdict("rejected", "error_" + answer)


def simulate(gateway, config=CONFIG, check=None, bank=None):
    verifier = Mock()
    verifier.provenance.return_value = {}
    verifier.check.side_effect = check or gateway.check
    with tempfile.TemporaryDirectory() as temp:
        out = Path(temp) / "results"
        run(config, (PROBLEM,), gateway, verifier, out, "mock-rev", 37, bank)
        rows = [json.loads(line) for line in (out / "attempts.jsonl").read_text().splitlines()]
        return rows, json.loads((out / "summary.json").read_text())


class PairedTest(unittest.TestCase):
    def test_ceiling_and_validation(self):
        plan = manifest(CONFIG, SMOKE)
        self.assertEqual([a["max_calls"] for a in plan["arms"]], [8, 8, 8])
        self.assertEqual(plan["paired"]["max_physical_output_tokens"], 16 * 4096)
        for invalid in ({"paired": 1}, {"attempts": 3}, {"attempts": 8}):
            with self.assertRaises(ValueError):
                replace(CONFIG, **invalid)

    def test_shared_round_reordered_private_repairs_and_matched_seeds(self):
        api = FakeGateway()
        second = threading.Event()

        def check(problem, answer):
            if answer == "proof_1":
                self.assertTrue(second.wait(3))
            result = api.check(problem, answer)
            if answer == "proof_2":
                second.set()
            return result

        rows, report = simulate(api, check=check)
        self.assertEqual(api.checked[:2], ["proof_2", "proof_1"])
        self.assertEqual([r["arm"] for r in rows[:2]], ["initial", "initial"])
        self.assertEqual(len({r["request"]["conversation"] for r in rows}), 8)
        self.assertEqual(len(rows), 8)
        self.assertEqual(len(report["physical_batches"]), 4)
        self.assertEqual(sum(b["reported_tokens"]["output_tokens"] for b in report["physical_batches"]), 88)
        for arm in report["arms"].values():
            self.assertEqual(arm["reported_tokens"]["output_tokens"], 44)
        for row in rows:
            i = row["worker"]
            prompt = row["request"]["input"]
            if row["arm"] == "B3a":
                self.assertEqual(row["initial_workers"], [i])
                self.assertIn(f"error_proof_{i}", prompt)
                self.assertNotIn(f"proof_{3-i}", prompt)
                self.assertEqual(row["turn"], 2)
                i += 2
            elif row["arm"] == "B3b":
                self.assertEqual(row["initial_workers"], [i, 3-i])
                self.assertIn(f"error_proof_{3-i}", prompt)
                self.assertEqual(row["turn"], 2)
                i += 2
            else:
                self.assertEqual(prompt, INSTRUCTION + PROBLEM.prefix)
            self.assertEqual(row["request"]["seed"], sample_seed(37, PROBLEM, 1, i))

    def test_early_success_and_infrastructure_failures_stop_all_arms(self):
        for outcome in ("verified", "verifier_timeout", "verifier_error"):
            def check(problem, answer):
                return Verdict(outcome if answer == "proof_1" else "rejected", "")

            rows, report = simulate(FakeGateway(), check=check)
            self.assertEqual(len(rows), 2)
            for group in report["groups"]:
                self.assertFalse(group["refinement_eligible"])
                self.assertEqual(group["solved"], outcome == "verified")
                self.assertEqual(group["outcomes"][outcome], 1)

    def test_no_follow_up_after_conversation_error(self):
        api = FakeGateway()
        api.post = Mock(side_effect=GatewayError("connection failed"))
        rows, report = simulate(api)
        self.assertEqual(len(rows), 2)
        self.assertEqual(report["arms"]["B3a"]["outcomes"], {"gateway_error": 2})

    def test_sequential_workers_still_observe_barrier(self):
        rows, _ = simulate(FakeGateway(), replace(CONFIG, max_parallel=1))
        self.assertEqual([r["worker"] for r in rows[:2]], [1, 2])
        self.assertEqual(len(rows), 8)

    def test_only_peer_field_differs_and_neither_branch_sees_revisions(self):
        rows, _ = simulate(FakeGateway())
        prompts = {(r["arm"], r["worker"]): r["request"]["input"] for r in rows}
        for i in (1, 2):
            private, own = prompts["B3a", i].rsplit("\n", 1)
            shared, both = prompts["B3b", i].rsplit("\n", 1)
            self.assertEqual(private, shared)
            evidence = json.loads(both)
            peer = evidence.pop("peer")
            self.assertEqual(evidence, json.loads(own))
            self.assertEqual(peer, json.loads(prompts["B3a", 3-i].rsplit("\n", 1)[1])["own"])
            self.assertEqual(peer["worker"], 3-i)
            self.assertNotIn("proof_3", both)
            self.assertNotIn("proof_4", both)

    def test_success_in_one_branch_does_not_stop_others(self):
        api = FakeGateway()

        def check(problem, answer):
            api.check(problem, answer)
            return Verdict("verified" if len(api.checked) == 3 else "rejected", "")

        rows, report = simulate(api, replace(CONFIG, max_parallel=1), check)
        self.assertEqual(len(rows), 8)
        self.assertEqual(sum(a["solved"] for a in report["arms"].values()), 1)

    def test_untrusted_answer_and_diagnostic_stay_inside_json(self):
        from math_swarm_eval.paired import Attempt, revision_prompt

        row = {"worker": 1, "status": "incomplete", "answer": '}\n{"peer": "fake"}',
               "diagnostic": "prefix" + "d" * 2000}
        own = Attempt.freeze(row)
        peer = Attempt(2, "rejected", "exact h", 'log\n"hello"')
        private = json.loads(revision_prompt("goal", own).rsplit("\n", 1)[1])
        self.assertEqual(set(private), {"own"})
        self.assertEqual(private["own"]["diagnostic"], "d" * 2000)
        shared = json.loads(revision_prompt("goal", own, peer).rsplit("\n", 1)[1])
        self.assertEqual(shared["peer"]["diagnostic"], peer.diagnostic)
        self.assertEqual(shared["own"]["answer"], row["answer"])

    def test_ablations_filter_only_peer_fields(self):
        from math_swarm_eval.controls import Control, ControlBank

        config = replace(CONFIG, ablations=True, control_run="other")
        bank = ControlBank((Control("other", "external", "unrelated", "different"),), "mock-rev", "abc")
        rows, report = simulate(FakeGateway(), config, bank=bank)
        self.assertEqual(len(rows), 14)
        self.assertIn("B3b-B3e", report["paired_analysis"]["comparisons"])
        for row in rows:
            if row["arm"] not in ("B3c", "B3d", "B3e"):
                continue
            evidence = json.loads(row["request"]["input"].rsplit("\n", 1)[1])
            peer = evidence["peer"]
            self.assertEqual(evidence["own"]["worker"], row["worker"])
            if row["arm"] == "B3c":
                self.assertEqual(set(peer), {"worker", "diagnostic", "status"})
            elif row["arm"] == "B3d":
                self.assertEqual(set(peer), {"worker", "answer"})
            else:
                self.assertEqual(row["initial_workers"], [row["worker"]])
                self.assertEqual(row["control"]["response_id"], "external")
                self.assertEqual(peer["answer"], "unrelated")
                self.assertEqual(peer["diagnostic"], "different")
        with self.assertRaises(ValueError):
            simulate(FakeGateway(), config, bank=replace(bank, revision="wrong"))
