"""Issue and journal one inference attempt, then score logical or physical groups."""

import hashlib
import json
import time
from collections import Counter
from dataclasses import dataclass, field
from threading import Lock
from typing import TextIO

from .gateway import Gateway, GatewayError, answer_text
from .lemmas import Fact, compose
from .plan import Config, Problem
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


@dataclass
class Trial:
    config: Config
    gateway: Gateway
    verifier: Verifier
    problem: Problem
    trial: int
    seed: int
    log: TextIO
    _lock: Lock = field(default_factory=Lock, init=False)

    def attempt(self, arm: str, worker: int, turn: int, index: int, prompt: str,
                conversation: str | None = None, *, sources: tuple[int, ...] = (),
                control: dict | None = None, lemma: Problem | None = None,
                facts: tuple[Fact, ...] = ()) -> dict:
        row = {"arm": arm, "problem": self.problem.name, "trial": self.trial,
               "worker": worker, "turn": turn}
        if lemma:
            row["lemma"] = lemma.name
        if facts:
            row["supplied_facts"] = [fact.provenance() for fact in facts]
        if control is not None:
            row["control"] = control
        if sources:
            row["initial_workers"] = sources
        try:
            if conversation is None:
                conversation = self.gateway.post("conversations", {})["id"]
            row["request"] = {
                "model": self.config.model, "input": prompt, "conversation": conversation,
                "max_output_tokens": self.config.max_output_tokens, "temperature": self.config.temperature,
                "seed": sample_seed(self.seed, self.problem, self.trial, index),
                "store": True, "stream": False,
            }
            start = time.monotonic()
            response = self.gateway.post("responses", row["request"])
        except GatewayError as exc:
            row.update(status="gateway_error", diagnostic=str(exc))
            if "request" in row:
                row["request_seconds"] = time.monotonic() - start
        else:
            row.update(request_seconds=time.monotonic() - start, response_id=response["id"],
                       response_status=response.get("status"), usage=response.get("usage"),
                       answer=answer_text(response))
            start = time.monotonic()
            candidate = row["answer"]
            if facts:
                candidate = compose(candidate, facts)
                row["assembled_answer"] = candidate
            verdict = judge(row["response_status"], candidate, self.verifier, lemma or self.problem)
            row.update(status=verdict.status, diagnostic=verdict.diagnostic,
                       judging_seconds=time.monotonic() - start)
        with self._lock:
            self.log.write(json.dumps(row, ensure_ascii=False) + "\n")
            self.log.flush()
        return row


def score(config: Config, arm: str, rows: list[dict], elapsed: float) -> dict:
    """Score a nonempty group of attempts from one problem and trial."""
    counts = Counter()
    tokens = Counter()
    missing_usage = over_limit = 0

    for row in rows:
        status = row["status"]
        # A verified intermediate goal never establishes the original theorem.
        counts["lemma_verified" if "lemma" in row and status == "verified" else status] += 1
        if "request" not in row:
            continue  # Conversation creation failed before generation.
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

    return {
        "arm": arm, "problem": rows[0]["problem"], "trial": rows[0]["trial"],
        "solved": counts["verified"] > 0, "outcomes": dict(counts),
        "judging_seconds": sum(row.get("judging_seconds", 0) for row in rows),
        "reported_tokens": dict(tokens), "requests_missing_usage": missing_usage,
        "requests_over_limit": over_limit, "wall_seconds": elapsed,
    }
