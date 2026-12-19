"""Run Lean's sandboxed comparator in a disposable project per candidate."""

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import textwrap
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from .plan import SMOKE, Problem

AXIOMS = ["propext", "Quot.sound", "Classical.choice"]
TEMPLATE_FILES = ("lean-toolchain", "lakefile.toml", "lake-manifest.json")


@dataclass(frozen=True)
class Verdict:
    status: str
    diagnostic: str


def tactics(answer: str) -> str:
    """Accept a tactic body or one fenced Lean block, never a replacement statement."""
    answer = answer.strip()
    if "```" in answer:
        match = re.fullmatch(r"```(?:lean4?)?\s*\n(.*?)\n```", answer, re.DOTALL)
        if not match or "```" in match[1]:
            return ""
        answer = textwrap.dedent(match[1]).strip()
    return answer


def _lake(project: Path, args: list[str], timeout: int) -> tuple[int, str]:
    env = {k: os.environ[k] for k in ("PATH", "HOME", "ELAN_HOME") if k in os.environ}
    # Lake starts child processes. Kill the entire process group on timeout.
    with tempfile.TemporaryFile() as log:
        with subprocess.Popen(
            ["lake", *args], cwd=project, env=env, start_new_session=True,
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
        ) as proc:
            try:
                code = proc.wait(timeout)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                raise
        log.seek(max(0, log.tell() - 4096))
        return code, log.read(4096).decode(errors="replace").strip()


@dataclass(frozen=True)
class Verifier:
    template: Path
    timeout: int = 180

    def provenance(self) -> dict:
        return {
            "toolchain": (self.template / "lean-toolchain").read_text().strip(),
            "sha256": {f: hashlib.sha256((self.template / f).read_bytes()).hexdigest()
                       for f in TEMPLATE_FILES},
            "permitted_axioms": AXIOMS,
            "timeout_seconds": self.timeout,
        }

    @contextmanager
    def project(self):
        with tempfile.TemporaryDirectory(prefix="proof-eval-") as tmp:
            root = Path(tmp)
            for name in TEMPLATE_FILES:
                shutil.copyfile(self.template / name, root / name)
            packages = self.template / ".lake/packages"
            if packages.exists():
                (root / ".lake").mkdir()
                # Never share writable compiler state between candidate builds.
                subprocess.run(
                    ["cp", "-a", "--reflink=auto", str(packages), str(root / ".lake")],
                    check=True, timeout=self.timeout,
                )
            yield root

    def check(self, problem: Problem, answer: str) -> Verdict:
        body = tactics(answer)
        if not body:
            return Verdict("invalid_format", "Expected only the tactic body following := by")
        config = {
            "challenge_module": "Challenge", "solution_module": "Solution",
            "theorem_names": [problem.name], "permitted_axioms": AXIOMS,
        }
        try:
            with self.project() as root:
                (root / "Challenge.lean").write_text(problem.source + "\n")
                solution = problem.prefix + "\n" + textwrap.indent(body, "  ") + "\n"
                (root / "Solution.lean").write_text(solution)
                (root / "comparator.json").write_text(json.dumps(config))
                code, log = _lake(root, ["comparator"], self.timeout)
        except subprocess.TimeoutExpired:
            return Verdict("verifier_timeout", "Lean check exceeded its time limit")
        except (OSError, subprocess.CalledProcessError) as exc:
            return Verdict("verifier_error", str(exc))
        if code == 0:
            return Verdict("verified", "")
        if code == 1:
            return Verdict("rejected", log)
        return Verdict("verifier_error", log or f"Lake exited with {code}")

    def preflight(self, suite: tuple[Problem, ...]) -> None:
        """Check the toolchain and trusted problems before any inference."""
        for answer, expected in (("rfl", "verified"), ("sorry", "rejected")):
            result = self.check(SMOKE[0], answer)
            if result.status != expected:
                raise RuntimeError(f"Expected {expected}, got {result}")
        # Only bundled statements or pinned Git blobs go through this command.
        # Model text is processed exclusively by the sandboxed comparator.
        with self.project() as root:
            for problem in suite:
                (root / "Challenge.lean").write_text(problem.source + "\n")
                code, log = _lake(root, ["env", "lean", "Challenge.lean"], self.timeout)
                if code:
                    raise RuntimeError(f"Invalid challenge {problem.name}. {log}")
