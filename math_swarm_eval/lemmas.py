"""Local facts from separately checked, fixed intermediate goals."""

import hashlib
import textwrap
from dataclasses import dataclass

from .plan import SUBGOALS, Problem
from .verify import tactics


@dataclass(frozen=True)
class Fact:
    worker: int
    statement: str
    body: str
    response_id: str

    @property
    def declaration(self) -> str:
        return f"have fact_{self.worker} : {self.statement}"

    @property
    def proof(self) -> str:
        return self.declaration + " := by\n" + textwrap.indent(self.body, "  ") + "\n"

    def provenance(self) -> dict:
        return {"worker": self.worker, "response_id": self.response_id,
                "sha256": hashlib.sha256(self.proof.encode()).hexdigest()}


def verified_facts(target: Problem, rows: list[dict]) -> tuple[Fact, ...]:
    facts = []
    for row in rows:
        if row["status"] != "verified":
            continue
        i = row["worker"]
        body = tactics(row["answer"])
        if not body or row["lemma"] != f"{target.name}_part_{i}":
            raise ValueError("Verified helper does not match the expected subgoal")
        facts.append(Fact(i, SUBGOALS[target.name].parts[i - 1], body, row["response_id"]))
    return tuple(facts)


def synthesis_prompt(target: Problem, facts: tuple[Fact, ...]) -> str:
    available = "\n".join(fact.declaration for fact in facts) or "(none)"
    return ("Complete the Lean 4 proof. The listed local facts are already in scope. "
            "Return only the remaining tactic body, without sorry or prose.\n\n"
            + target.prefix + "\n\nAvailable local facts\n" + available)


def compose(answer: str, facts: tuple[Fact, ...]) -> str:
    """Both the supplied proofs and the remaining tactics must check together."""
    body = tactics(answer)
    if not body:
        return ""
    return "".join(fact.proof for fact in facts) + body
