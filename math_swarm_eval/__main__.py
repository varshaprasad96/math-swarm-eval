import argparse
import json
from pathlib import Path

from .plan import Config, manifest, problems


def main():
    parser = argparse.ArgumentParser(description="Plan a Lean proof evaluation")
    parser.add_argument("command", choices=["plan"])
    parser.add_argument("--config", type=Path, default=Path("baseline.toml"))
    parser.add_argument("--minif2f", type=Path, help="Local miniF2F-lean4 repository")
    args = parser.parse_args()
    try:
        config = Config.load(args.config)
        suite = problems(args.minif2f)
        print(json.dumps(manifest(config, suite), indent=2))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
