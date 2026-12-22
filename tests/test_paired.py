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


def simulate(gateway, config=CONFIG, check=None):
    verifier = Mock()
    verifier.provenance.return_value = {}
    verifier.check.side_effect = check or gateway.check
    with tempfile.TemporaryDirectory() as temp:
        out = Path(temp) / "results"
        run(config, (PROBLEM,), gateway, verifier, out, "mock-rev", 37)
        rows = [json.loads(line) for line in (out / "attempts.jsonl").read_text().splitlines()]
        return rows, json.loads((out / "summary.json").read_text())


class PairedTest(unittest.TestCase):
    def test_ceiling_and_validation(self):
        plan = manifest(CONFIG, SMOKE)
        self.assertEqual([a["max_calls"] for a in plan["arms"]], [8, 8])
        self.assertEqual(plan["paired"]["max_physical_output_tokens"], 12 * 4096)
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
        self.assertEqual(len({r["request"]["conversation"] for r in rows}), 6)
        self.assertEqual(len(rows), 6)
        self.assertEqual(len(report["physical_batches"]), 3)
        self.assertEqual(sum(b["reported_tokens"]["output_tokens"] for b in report["physical_batches"]), 66)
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
        self.assertEqual(len(rows), 6)
