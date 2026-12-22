import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from math_swarm_eval.controls import load_bank
from math_swarm_eval.plan import SMOKE, Config, Problem, manifest, problems

VALID = (Problem("valid_fixture", "theorem valid_fixture : True := by sorry"),)


class ControlTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        base = Config("model", 0.6, 100, 4, 1, 1, split="valid")
        self.config = replace(base, paired=True, ablations=True, split="test", control_run=tmp.name)
        meta = manifest(base, VALID)
        meta["declared_model_revision"] = "v1"
        (self.root / "manifest.json").write_text(json.dumps(meta))
        self.journal = self.root / "attempts.jsonl"
        self.sample = {"arm": "B2", "status": "rejected", "problem": VALID[0].name,
                       "response_id": "a", "answer": "too long", "diagnostic": "error"}

    def test_load_disjoint_rejected_controls_and_match_length(self):
        entries = [self.sample, {**self.sample, "response_id": "b", "answer": "rfl"},
                   {**self.sample, "response_id": "c", "status": "verified", "answer": "rfl"}]
        self.journal.write_text("".join(json.dumps(row) + "\n" for row in entries))
        bank = load_bank(self.config, SMOKE[1:], VALID)
        self.assertEqual(len(bank.entries), 2)
        control, difference = bank.nearest("foo", "error")
        self.assertEqual((control.response_id, difference), ("b", 0))
        self.assertEqual(len(bank.journal_sha256), 64)

    def test_reject_overlap_bad_provenance_or_empty_control_bank(self):
        self.journal.write_text(json.dumps(self.sample))
        with self.assertRaises(ValueError):
            load_bank(self.config, VALID, VALID)
        with self.assertRaises(ValueError):
            load_bank(replace(self.config, model="other"), SMOKE[1:], VALID)
        with self.assertRaises(ValueError):
            load_bank(self.config, VALID, SMOKE[1:])
        for change in ({"problem": "foreign"}, {"arm": "B1"}, {"status": "verified"}):
            self.journal.write_text(json.dumps({**self.sample, **change}))
            with self.assertRaises(ValueError):
                load_bank(self.config, SMOKE[1:], VALID)

    def test_invalid_split_and_allocation(self):
        for change in ({"paired": False}, {"ablations": False}, {"split": "valid"}, {"split": "all"}):
            with self.assertRaises(ValueError):
                replace(self.config, **change)
        with self.assertRaises(ValueError):
            problems(None, "test")
        plan = manifest(self.config, SMOKE[1:])
        self.assertEqual(plan["paired"]["max_physical_calls"], 14)
        self.assertEqual(len(plan["arms"]), 6)
