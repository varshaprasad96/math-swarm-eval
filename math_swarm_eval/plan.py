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
    split: str = "pilot"
    ablations: bool = False
    lemma_sharing: bool = False
    control_run: str | None = None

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
        if self.split not in ("pilot", "valid", "test"):
            raise ValueError("split must be pilot, valid or test")
        if type(self.ablations) is not bool or (self.ablations and not self.paired):
            raise ValueError("ablations requires paired mode")
        if type(self.lemma_sharing) is not bool or (
            self.lemma_sharing and (not self.paired or self.ablations or self.split != "pilot")
        ):
            raise ValueError("lemma_sharing requires paired pilot mode without ablations")
        if self.control_run is not None and (
            not self.ablations or self.split == "valid"
            or not isinstance(self.control_run, str) or not self.control_run.strip()
        ):
            raise ValueError("control_run requires ablations on the pilot or test split")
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
    if config.lemma_sharing:
        return (Arm("L0", 2, 2), Arm("L1", 2, 2))
    if config.paired:
        names = ["B3a", "B3b"]
        if config.ablations:
            names.extend(["B3c", "B3d"])
        if config.control_run:
            names.append("B3e")
        return (Arm("B2", 4, 1), *(Arm(name, 2, 2) for name in names))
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


# Fixed intermediate goals share the corresponding target's local hypotheses.
@dataclass(frozen=True)
class Decomposition:
    conclusion: str
    parts: tuple[str, str]


SUBGOALS = {
    "swap_demo": Decomposition("q ∧ p", ("p", "q")),
    "mathd_algebra_141": Decomposition("(a^2 + b^2) = 369",
                                        ("a + b = 27", "(a + b)^2 = a^2 + b^2 + 2 * (a * b)")),
    "mathd_algebra_142": Decomposition("m + b = 5", ("m = -1", "b = 6")),
    "mathd_algebra_143": Decomposition("f (g 2) = 8", ("g 2 = 7", "f 7 = 8")),
}


def subgoals(target: Problem) -> tuple[Problem, ...]:
    if target.name not in SUBGOALS:
        raise ValueError(f"No pinned subgoals for {target.name}")
    template = SUBGOALS[target.name]
    suffix = template.conclusion + " := by"
    header = target.prefix.removesuffix(suffix).rstrip()
    if not header.endswith(" :"):
        raise ValueError(f"Unexpected target statement for {target.name}")
    result = []
    for i, statement in enumerate(template.parts, 1):
        name = f"{target.name}_part_{i}"
        source = header.replace(f"theorem {target.name}", f"theorem {name}", 1)
        result.append(Problem(name, f"{source} {statement} := by sorry"))
    return tuple(result)


def challenges(config: Config, suite: tuple[Problem, ...]) -> tuple[Problem, ...]:
    if config.lemma_sharing:
        return suite + tuple(part for target in suite for part in subgoals(target))
    return suite


def problems(repo: Path | None, split: str = "pilot") -> tuple[Problem, ...]:
    """Always use the pinned git objects, ignoring local changes to benchmark files."""
    if repo is None:
        if split != "pilot":
            raise ValueError("The full splits require --minif2f")
        return SMOKE
    folder = "Valid" if split == "valid" else "Test"
    tree = f"{MINIF2F_REV}:MiniF2F/{folder}"
    if split == "pilot":
        names = [f"mathd_algebra_{number}" for number in ALGEBRA_IDS]
    elif split in ("valid", "test"):
        files = subprocess.check_output(["git", "-C", str(repo), "ls-tree", "--name-only", tree],
                                        text=True).splitlines()
        names = [name.removesuffix(".lean") for name in files if name.endswith(".lean")]
        if len(names) != 244:
            raise ValueError(f"Incomplete pinned {folder} split")
    else:
        raise ValueError(f"Unknown split {split}")
    result = []
    for name in names:
        obj = f"{tree}/{name}.lean"
        proc = subprocess.run(
            ["git", "-C", str(repo), "cat-file", "blob", obj], capture_output=True,
        )
        if proc.returncode:
            raise ValueError(f"Unable to read {obj} from {repo}. Use a full miniF2F-lean4 clone.")
        result.append(Problem(name, proc.stdout.decode("utf-8").rstrip()))
    return tuple(result)


def manifest(config: Config, suite: tuple[Problem, ...]) -> dict:
    repeats = len(suite) * config.trials
    split = "Valid" if config.split == "valid" else "Test"
    plan = {
        "config": asdict(config),
        "dataset": "smoke" if all(p in SMOKE for p in suite) else f"miniF2F-lean4/{split}@{MINIF2F_REV}",
        "problem_sha256": {p.name: p.sha256 for p in suite},
        "arms": [
            {**asdict(arm), "max_calls": arm.calls * repeats,
             "max_output_tokens": arm.calls * repeats * config.max_output_tokens}
            for arm in arms(config)
        ],
    }
    if config.lemma_sharing:
        plan["subgoals"] = {
            p.name: {part.name: part.sha256 for part in subgoals(p)} for p in suite
        }
    if config.paired:
        calls = (2 + 2 * len(arms(config))) * repeats
        plan["paired"] = {
            "initial_workers": [1, 2], "stop_after_initial_success": not config.lemma_sharing,
            "max_physical_calls": calls, "max_physical_output_tokens": calls * config.max_output_tokens,
        }
    return plan
