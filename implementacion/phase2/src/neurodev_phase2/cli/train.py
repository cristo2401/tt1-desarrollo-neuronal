"""CLI segura para experimentos estructurales entrenados de Phase 2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from neurodev_phase2.experiments.runner import (
    execute,
    load_config,
    validate_training_config,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--project-dir", type=Path, default=Path.cwd())
    parser.add_argument("--override", action="append", default=[])
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config, tuple(args.override))
    condition = validate_training_config(config)
    payload = {
        "status": "VALIDATED",
        "condition": config["condition"],
        "training_enabled": bool(config["runtime"]["training_enabled"]),
        "execute_requested": bool(args.execute),
        "schedule": condition["schedule"],
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    if not args.execute:
        return
    if not bool(config["runtime"]["training_enabled"]):
        raise PermissionError("training requires runtime.training_enabled=true and --execute")
    run_dir = execute(config, args.project_dir.resolve())
    print(f"run completed: {run_dir}")


if __name__ == "__main__":
    main()
