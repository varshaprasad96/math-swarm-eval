import argparse
import json
import subprocess
from pathlib import Path

from .controls import load_bank
from .gateway import Gateway
from .plan import SUBGOALS, Config, manifest, problems
from .runner import preflight, run
from .verify import Verifier


def main():
    parser = argparse.ArgumentParser(description="Evaluate Lean proofs with Agentic API")
    commands = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", type=Path, default=Path("baseline.toml"))
    common.add_argument("--minif2f", type=Path, help="Local miniF2F-lean4 repository")
    commands.add_parser("plan", parents=[common], help="Inspect the budget without running")
    commands.add_parser("check", parents=[common], help="Test the verifier and challenges")
    live = commands.add_parser("run", parents=[common], help="Run all arms and save results")
    live.add_argument("--output", type=Path, required=True, help="New directory for this run")
    live.add_argument("--base-url", default="http://127.0.0.1:9000/v1")
    live.add_argument("--revision", required=True, help="Deployed model revision")
    live.add_argument("--seed", type=int, default=0, help="Base seed for paired sampling")
    args = parser.parse_args()
    try:
        config = Config.load(args.config)
        suite = problems(args.minif2f, config.split)
        if config.lemma_sharing:
            suite = tuple(p for p in suite if p.name in SUBGOALS)
            if not suite:
                raise ValueError("No supported targets for lemma sharing")
        bank = None
        if config.control_run:
            bank = load_bank(config, suite, problems(args.minif2f, "valid"))
        verifier = Verifier(Path("lean/mathlib" if args.minif2f else "lean/smoke"))
        if args.command == "run":
            summary = run(config, suite, Gateway(args.base_url), verifier,
                          args.output, args.revision, args.seed, bank)
            print(json.dumps(summary, indent=2))
            errors = {"gateway_error", "verifier_error", "verifier_timeout"}
            if any(errors.intersection(a["outcomes"]) or a["requests_over_limit"]
                   or a["requests_missing_usage"] for a in summary.values()):
                parser.exit(1, "Check the run for infrastructure or token accounting errors.\n")
        else:
            plan = manifest(config, suite)
            if bank:
                plan["control_journal_sha256"] = bank.journal_sha256
            if args.command == "check":
                preflight(config, suite, verifier)
                plan["verifier"] = verifier.provenance()
            print(json.dumps(plan, indent=2))
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
