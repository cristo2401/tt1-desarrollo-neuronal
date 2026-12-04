"""Ejecuta una vida supervisada multidominio; actualiza pesos sólo con --execute."""

from __future__ import annotations

import argparse
from pathlib import Path

from neurodev_phase35.experiments.runner import load_config
from neurodev_phase35.experiments.supervised_runner import execute_supervised_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--project-dir", type=Path, default=Path.cwd())
    parser.add_argument("--override", action="append", default=[])
    parser.add_argument("--control-plan", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.execute:
        raise PermissionError("multidomain training requires --execute")
    config = load_config(args.config.resolve(), tuple(args.override))
    run = execute_supervised_experiment(
        config,
        args.project_dir.resolve(),
        control_plan_path=args.control_plan.resolve() if args.control_plan else None,
    )
    print(f"completed multidomain run: {run}")


if __name__ == "__main__":
    main()
