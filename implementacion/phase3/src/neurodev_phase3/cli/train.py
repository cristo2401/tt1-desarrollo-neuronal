"""CLI explícita para ejecutar una vida o la matriz factorial de Phase 3."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from neurodev_phase3.experiments.lifetime_runner import (
    execute_lifetime,
    load_lifetime_config,
    validate_lifetime_config,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--project-dir", type=Path, default=Path.cwd())
    parser.add_argument("--override", action="append", default=[])
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    config = load_lifetime_config(args.config, tuple(args.override))
    validate_lifetime_config(config)
    print(
        json.dumps(
            {
                "status": "VALIDATED",
                "suite": config["suite"],
                "condition": config["condition"],
                "seed": config["runtime"]["seed"],
                "execute_requested": args.execute,
            },
            indent=2,
            sort_keys=True,
        )
    )
    if not args.execute:
        return
    run_dir = execute_lifetime(config, args.project_dir.resolve())
    print(f"run completed: {run_dir}")


if __name__ == "__main__":
    main()
