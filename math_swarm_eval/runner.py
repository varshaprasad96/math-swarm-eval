"""One fresh conversation per worker. Only B1 carries feedback across turns."""

import hashlib
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

from .gateway import Gateway, GatewayError, answer_text
from .plan import Arm, Config, Problem, arms, manifest
from .verify import Verifier, Verdict

INSTRUCTION = (
    "Prove the Lean 4 theorem below. Return only the tactic body after := by, "
    "without repeating the statement, using sorry, or adding prose.\n\n"
)
REVISABLE = {"rejected", "invalid_format", "incomplete"}


def sample_seed(seed: int, problem: Problem, trial: int, index: int) -> int:
    # Pair B1's nth turn with B2's nth worker. Backends may ignore this extension.
    key = f"{seed}/{problem.sha256}/{trial}/{index}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "big") % (2**31)


def judge(status: str | None, answer: str, verifier: Verifier, problem: Problem) -> Verdict:
    if status == "incomplete":
        return Verdict("incomplete", "The response was incomplete. Try a shorter proof.")
    if status != "completed":
        return Verdict("gateway_error", f"Response status {status}")
    return verifier.check(problem, answer)


def evaluate_group(config: Config, gateway: Gateway, verifier: Verifier, problem: Problem,
                   trial: int, arm: Arm, seed: int, log) -> dict:
    """Evaluate one problem/trial/arm and flush each result as it finishes."""
    started = time.monotonic()
    lock = Lock()
    counts = Counter()
    tokens = Counter()
    missing_usage = over_limit = 0

    def record(row: dict):
        nonlocal missing_usage, over_limit
        with lock:
            log.write(json.dumps(row, ensure_ascii=False) + "\n")
            log.flush()
            counts[row["status"]] += 1
            if "request" not in row:
                return  # Conversation creation failed before generation.
            usage = row.get("usage")
            usage = usage if isinstance(usage, dict) else {}
            inputs, outputs = usage.get("input_tokens"), usage.get("output_tokens")
            if type(inputs) is int and inputs >= 0:
                tokens["input_tokens"] += inputs
            if type(outputs) is int and outputs >= 0:
                tokens["output_tokens"] += outputs
                over_limit += outputs > config.max_output_tokens
            # The gateway can default absent upstream counters to zero.
            if (type(inputs) is not int or inputs <= 0 or type(outputs) is not int
                    or outputs < 0 or (outputs == 0 and row.get("answer"))):
                missing_usage += 1
            details = usage.get("input_tokens_details")
            cached = details.get("cached_tokens") if isinstance(details, dict) else None
            if type(cached) is int and cached >= 0:
                tokens["cached_tokens"] += cached

    def worker(number: int):
        info = {"arm": arm.name, "problem": problem.name, "trial": trial, "worker": number}
        try:
            conversation = gateway.post("conversations", {})["id"]
        except GatewayError as exc:
            record({**info, "status": "gateway_error", "diagnostic": str(exc)})
            return
        prompt = INSTRUCTION + problem.prefix
        for turn in range(1, arm.turns + 1):
            request = {
                "model": config.model, "input": prompt, "conversation": conversation,
                "max_output_tokens": config.max_output_tokens, "temperature": config.temperature,
                "seed": sample_seed(seed, problem, trial, (number - 1) * arm.turns + turn),
                "store": True, "stream": False,
            }
            row = {**info, "turn": turn, "request": request}
            start = time.monotonic()
            try:
                response = gateway.post("responses", request)
            except GatewayError as exc:
                record({**row, "status": "gateway_error", "diagnostic": str(exc),
                        "request_seconds": time.monotonic() - start})
                return
            row.update(request_seconds=time.monotonic() - start, response_id=response["id"],
                       response_status=response.get("status"), usage=response.get("usage"),
                       answer=answer_text(response))
            start = time.monotonic()
            verdict = judge(row["response_status"], row["answer"], verifier, problem)
            record({**row, "status": verdict.status, "diagnostic": verdict.diagnostic,
                    "judging_seconds": time.monotonic() - start})
            if verdict.status not in REVISABLE:
                return
            prompt = ("Try the same theorem again. Return only the corrected tactic body.\n"
                      f"Previous check ({verdict.status})\n{verdict.diagnostic[-2000:]}")

    with ThreadPoolExecutor(max_workers=min(arm.workers, config.max_parallel)) as pool:
        list(pool.map(worker, range(1, arm.workers + 1)))
    return {
        "arm": arm.name, "problem": problem.name, "trial": trial,
        "solved": counts["verified"] > 0, "outcomes": dict(counts),
        "reported_tokens": dict(tokens), "requests_missing_usage": missing_usage,
        "requests_over_limit": over_limit, "wall_seconds": time.monotonic() - started,
    }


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


def run(config: Config, suite: tuple[Problem, ...], gateway: Gateway, verifier: Verifier,
        destination: Path, revision: str, seed: int) -> dict:
    if not revision.strip():
        raise ValueError("Record the served model revision")
    destination.mkdir(parents=True, exist_ok=False)
    verifier.preflight(suite)
    metadata = {
        **manifest(config, suite), "started_at": datetime.now(timezone.utc).isoformat(),
        "declared_model_revision": revision, "seed": seed, "base_url": gateway.base_url,
        "verifier": verifier.provenance(), "request_timeout_seconds": gateway.timeout,
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted(Path(__file__).parent.glob("*.py"))},
    }
    (destination / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    groups = []
    with (destination / "attempts.jsonl").open("x", encoding="utf-8") as log:
        for problem in suite:
            for trial in range(1, config.trials + 1):
                for arm in arms(config):
                    groups.append(evaluate_group(config, gateway, verifier, problem, trial, arm, seed, log))
    summary = summarize(groups)
    report = {"arms": summary, "groups": groups}
    (destination / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return summary
