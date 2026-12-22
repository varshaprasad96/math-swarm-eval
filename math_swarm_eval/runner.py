"""Run baseline or paired proof experiments."""

import hashlib
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from .analysis import analyze
from .controls import ControlBank
from .execution import INSTRUCTION, REVISABLE, Trial, score
from .gateway import Gateway
from .lemmas import Fact, compose
from .paired import evaluate_pair
from .plan import SMOKE, Arm, Config, Problem, arms, challenges, manifest
from .verify import Verifier


def evaluate_group(config: Config, gateway: Gateway, verifier: Verifier, problem: Problem,
                   trial: int, arm: Arm, seed: int, log) -> dict:
    """Evaluate one problem/trial/arm and flush each result as it finishes."""
    started = time.monotonic()
    context = Trial(config, gateway, verifier, problem, trial, seed, log)

    def worker(number: int):
        conversation = None
        prompt = INSTRUCTION + problem.prefix
        rows = []
        for turn in range(1, arm.turns + 1):
            index = (number - 1) * arm.turns + turn
            row = context.attempt(arm.name, number, turn, index, prompt, conversation)
            rows.append(row)
            if row["status"] not in REVISABLE:
                break
            conversation = row["request"]["conversation"]
            prompt = ("Try the same theorem again. Return only the corrected tactic body.\n"
                      f"Previous check ({row['status']})\n{row['diagnostic'][-2000:]}")
        return rows

    with ThreadPoolExecutor(max_workers=min(arm.workers, config.max_parallel)) as pool:
        rows = [row for worker_rows in pool.map(worker, range(1, arm.workers + 1)) for row in worker_rows]
    return score(config, arm.name, rows, time.monotonic() - started)


def summarize(groups: list[dict]) -> dict:
    result = {}
    for arm in sorted({g["arm"] for g in groups}):
        runs = [g for g in groups if g["arm"] == arm]
        solved = sum(g["solved"] for g in runs)
        counts = Counter()
        tokens = Counter()
        for group in runs:
            counts.update(group["outcomes"])
            tokens.update(group["reported_tokens"])
        result[arm] = {
            "solved": solved, "problem_trials": len(runs), "success_rate": solved / len(runs),
            "outcomes": dict(counts), "reported_tokens": dict(tokens),
            "requests_missing_usage": sum(g["requests_missing_usage"] for g in runs),
            "requests_over_limit": sum(g["requests_over_limit"] for g in runs),
            "wall_seconds": sum(g["wall_seconds"] for g in runs),
        }
    return result


def preflight(config: Config, suite: tuple[Problem, ...], verifier: Verifier):
    verifier.preflight(challenges(config, suite))
    if config.lemma_sharing:
        facts = (Fact(1, "p", "exact h.1", "fixture"), Fact(2, "q", "exact h.2", "fixture"))
        known = compose("exact ⟨fact_2, fact_1⟩", facts)
        result = verifier.check(SMOKE[1], known)
        if result.status != "verified":
            raise RuntimeError(f"Composed smoke proof failed: {result}")


def run(config: Config, suite: tuple[Problem, ...], gateway: Gateway, verifier: Verifier,
        destination: Path, revision: str, seed: int, bank: ControlBank | None = None) -> dict:
    if bool(config.control_run) != (bank is not None) or (bank and bank.revision != revision):
        raise ValueError("Control bank and revision must match the planned run")
    if not revision.strip():
        raise ValueError("Record the served model revision")
    destination.mkdir(parents=True, exist_ok=False)
    preflight(config, suite, verifier)
    metadata = {
        **manifest(config, suite), "started_at": datetime.now(timezone.utc).isoformat(),
        "declared_model_revision": revision, "seed": seed, "base_url": gateway.base_url,
        "verifier": verifier.provenance(), "request_timeout_seconds": gateway.timeout,
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted(Path(__file__).parent.glob("*.py"))},
    }
    if bank:
        metadata["control_journal_sha256"] = bank.journal_sha256
    (destination / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    groups = []
    batches = []
    with (destination / "attempts.jsonl").open("x", encoding="utf-8") as log:
        for problem in suite:
            for trial in range(1, config.trials + 1):
                if config.paired:
                    context = Trial(config, gateway, verifier, problem, trial, seed, log)
                    logical, physical = evaluate_pair(context, bank)
                    groups.extend(logical)
                    batches.extend(physical)
                    continue
                for arm in arms(config):
                    groups.append(evaluate_group(config, gateway, verifier, problem, trial, arm, seed, log))
    summary = summarize(groups)
    report = {"arms": summary, "groups": groups}
    if config.paired:
        report["physical_batches"] = batches
        report["paired_analysis"] = analyze(config, groups, batches, seed)
    (destination / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return summary
