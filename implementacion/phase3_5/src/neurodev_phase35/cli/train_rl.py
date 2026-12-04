"""Entrena una vida DQN estructural; exige autorización explícita --execute."""

from __future__ import annotations

import argparse
from pathlib import Path

from neurodev_phase35.experiments.rl_runner import execute_rl_experiment
from neurodev_phase35.experiments.runner import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--project-dir", type=Path, default=Path.cwd())
    parser.add_argument("--override", action="append", default=[])
    parser.add_argument("--control-plan", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.execute:
        raise PermissionError("RL training requires --execute")
    config = load_config(args.config.resolve(), tuple(args.override))
    run = execute_rl_experiment(
        config,
        args.project_dir.resolve(),
        control_plan_path=args.control_plan.resolve() if args.control_plan else None,
    )
    print(f"completed RL run: {run}")


if __name__ == "__main__":
    main()
