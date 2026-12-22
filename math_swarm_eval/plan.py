"""Experiment inputs and the per-problem allocation of model calls."""

import hashlib
import re
import subprocess
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path

MINIF2F_REV = "5746b7d6c47855ce1294bed87329618ff7f1bc31"
ALGEBRA_IDS = (107, 113, 114, 125, 129, 137, 139, 141, 142, 143)


@dataclass(frozen=True)
class Config:
    model: str
    temperature: float
    max_output_tokens: int
    attempts: int
    trials: int
    max_parallel: int
    paired: bool = False
    exclusive_gpus: int | None = None

    @classmethod
    def load(cls, path: Path) -> "Config":
        with path.open("rb") as f:
            values = tomllib.load(f)
        try:
            return cls(**values)
        except TypeError as exc:
            raise ValueError(f"Invalid experiment configuration. {exc}") from exc

    def __post_init__(self):
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("A served model name is required")
        if type(self.temperature) not in (float, int) or not 0 <= self.temperature <= 2:
            raise ValueError("temperature must be between 0 and 2")
        for key in ("max_output_tokens", "attempts", "trials", "max_parallel"):
            value = getattr(self, key)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{key} must be a positive integer")
        if type(self.paired) is not bool:
            raise ValueError("paired must be a boolean")
        if self.exclusive_gpus is not None and (
            not self.paired or type(self.exclusive_gpus) is not int or self.exclusive_gpus < 1
        ):
            raise ValueError("exclusive_gpus requires paired mode and a positive integer")
        if self.paired and self.attempts != 4:
            raise ValueError("Paired trials require four attempts per arm (two initial and two follow-ups)")
        if self.attempts < 2:
            raise ValueError("Use at least two attempts for the extended baselines")


@dataclass(frozen=True)
class Arm:
    name: str
    workers: int
    turns: int

    @property
    def calls(self) -> int:
        return self.workers * self.turns


def arms(config: Config) -> tuple[Arm, ...]:
    if config.paired:
        return (Arm("B2", 4, 1), Arm("B3a", 2, 2), Arm("B3b", 2, 2))
    return (
        Arm("B0", 1, 1),
        Arm("B1", 1, config.attempts),
        Arm("B2", config.attempts, 1),
    )


@dataclass(frozen=True)
class Problem:
    name: str
    source: str

    def __post_init__(self):
        if not re.fullmatch(r"[A-Za-z_]\w*", self.name):
            raise ValueError("Invalid theorem name")
        if (f"theorem {self.name} " not in self.source.replace("\n", " ")
                or not self.source.endswith(":= by sorry") or self.source.count("sorry") != 1):
            raise ValueError(f"Expected one terminal proof hole for {self.name}")

    @property
    def prefix(self) -> str:
        return self.source.removesuffix(" sorry")

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.source.encode()).hexdigest()


SMOKE = (
    Problem("add_zero_demo", "theorem add_zero_demo (n : Nat) : n + 0 = n := by sorry"),
    Problem("swap_demo", "theorem swap_demo (p q : Prop) (h : p ∧ q) : q ∧ p := by sorry"),
)


def problems(repo: Path | None) -> tuple[Problem, ...]:
    """Always use the pinned git objects, ignoring local changes to benchmark files."""
    if repo is None:
        return SMOKE
    result = []
    for number in ALGEBRA_IDS:
        name = f"mathd_algebra_{number}"
        obj = f"{MINIF2F_REV}:MiniF2F/Test/{name}.lean"
        proc = subprocess.run(
            ["git", "-C", str(repo), "cat-file", "blob", obj], capture_output=True,
        )
        if proc.returncode:
            raise ValueError(f"Unable to read {obj} from {repo}. Use a full miniF2F-lean4 clone.")
        result.append(Problem(name, proc.stdout.decode("utf-8").rstrip()))
    return tuple(result)


def manifest(config: Config, suite: tuple[Problem, ...]) -> dict:
    repeats = len(suite) * config.trials
    plan = {
        "config": asdict(config),
        "dataset": "smoke" if suite == SMOKE else f"miniF2F-lean4/Test@{MINIF2F_REV}",
        "problem_sha256": {p.name: p.sha256 for p in suite},
        "arms": [
            {**asdict(arm), "max_calls": arm.calls * repeats,
             "max_output_tokens": arm.calls * repeats * config.max_output_tokens}
            for arm in arms(config)
        ],
    }
    if config.paired:
        calls = (2 + 2 * len(arms(config))) * repeats
        plan["paired"] = {
            "initial_workers": [1, 2], "stop_after_initial_success": True,
            "max_physical_calls": calls, "max_physical_output_tokens": calls * config.max_output_tokens,
        }
    return plan
