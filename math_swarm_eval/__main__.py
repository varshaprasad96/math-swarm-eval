import argparse
import json
import subprocess
from pathlib import Path

from .plan import Config, manifest, problems
from .verify import Verifier


def main():
    parser = argparse.ArgumentParser(description="Plan and check a Lean proof evaluation")
    parser.add_argument("command", choices=["plan", "check"])
    parser.add_argument("--config", type=Path, default=Path("baseline.toml"))
    parser.add_argument("--minif2f", type=Path, help="Local miniF2F-lean4 repository")
    args = parser.parse_args()
    try:
        config = Config.load(args.config)
        suite = problems(args.minif2f)
        plan = manifest(config, suite)
        if args.command == "check":
            verifier = Verifier(Path("lean/mathlib" if args.minif2f else "lean/smoke"))
            verifier.preflight(suite)
            plan["verifier"] = verifier.provenance()
        print(json.dumps(plan, indent=2))
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
