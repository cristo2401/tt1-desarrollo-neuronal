"""Valida o ejecuta un run Phase 3.5; nunca importa el cargador del test sellado."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from neurodev_phase35.experiments.runner import (
    execute_experiment,
    load_config,
    validate_config,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--project-dir", type=Path, default=Path.cwd())
    parser.add_argument("--condition", choices=(
        "ADAPTIVE", "STATIC_SMALL", "STATIC_FINAL", "STATIC_COMPUTE", "YOKED_COMPUTE"
    ))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--control-plan", type=Path)
    parser.add_argument("--override", action="append", default=[])
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    overrides = list(args.override)
    if args.condition:
        overrides.append(f"condition={args.condition}")
    if args.seed is not None:
        overrides.append(f"runtime.seed={args.seed}")
    config = load_config(args.config, tuple(overrides))
    validate_config(config)
    validation = {
        "status": "VALIDATED",
        "condition": config["condition"],
        "seed": config["runtime"]["seed"],
        "steps": config["training"]["steps"],
        "sealed_test_accessed": False,
        "execute_requested": args.execute,
    }
    print(json.dumps(validation, indent=2, sort_keys=True))
    if not args.execute:
        return
    run_dir = execute_experiment(
        config,
        args.project_dir.resolve(),
        control_plan_path=args.control_plan.resolve() if args.control_plan else None,
    )
    print(f"run completed: {run_dir}")


if __name__ == "__main__":
    main()
