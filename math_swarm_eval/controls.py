"""Select unrelated failures from a separate pinned miniF2F Valid run."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from .plan import MINIF2F_REV, Config, Problem


@dataclass(frozen=True)
class Control:
    problem: str
    response_id: str
    answer: str
    diagnostic: str


@dataclass(frozen=True)
class ControlBank:
    entries: tuple[Control, ...]
    revision: str
    journal_sha256: str

    def nearest(self, answer: str, diagnostic: str) -> tuple[Control, int]:
        def distance(entry: Control) -> int:
            return (abs(len(answer) - len(entry.answer))
                    + abs(len(diagnostic) - len(entry.diagnostic)))

        entry = min(self.entries, key=lambda item: (distance(item), item.response_id))
        return entry, distance(entry)


def load_bank(config: Config, suite: tuple[Problem, ...], valid: tuple[Problem, ...]) -> ControlBank:
    if not config.control_run:
        raise ValueError("Missing control run directory")
    root = Path(config.control_run)
    meta = json.loads((root / "manifest.json").read_text())
    hashes = {p.name: p.sha256 for p in valid}
    if (not isinstance(meta, dict) or not isinstance(meta.get("config"), dict)
            or meta.get("dataset") != f"miniF2F-lean4/Valid@{MINIF2F_REV}"
            or meta.get("problem_sha256") != hashes or meta["config"].get("model") != config.model
            or meta["config"].get("paired") or not meta.get("declared_model_revision")):
        raise ValueError("Controls require a matching baseline model on the pinned Valid split")
    if any(p.name in hashes or p.sha256 in hashes.values() for p in suite):
        raise ValueError("Control and evaluation problems must be disjoint")

    entries = []
    digest = hashlib.sha256()
    with (root / "attempts.jsonl").open("rb") as journal:
        for line in journal:
            digest.update(line)
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("Malformed control journal")
            if row.get("arm") != "B2" or row.get("status") != "rejected":
                continue
            if row.get("problem") not in hashes or not all(
                isinstance(row.get(k), str) and row[k] for k in ("answer", "response_id", "diagnostic")
            ):
                raise ValueError("Malformed control attempt")
            entries.append(Control(row["problem"], row["response_id"], row["answer"],
                                   row["diagnostic"][-2000:]))
    if not entries:
        raise ValueError("No rejected B2 attempts with diagnostics in the control run")
    return ControlBank(tuple(entries), meta["declared_model_revision"], digest.hexdigest())
