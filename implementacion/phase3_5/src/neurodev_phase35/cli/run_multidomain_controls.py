"""Construye y ejecuta los cuatro controles pareados de una vida multidominio adaptativa."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, cast

from neurodev_phase35.control.plans import build_paired_control_plan, save_plan
from neurodev_phase35.experiments.runner import load_config
from neurodev_phase35.experiments.supervised_runner import execute_supervised_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adaptive-run", type=Path, required=True)
    parser.add_argument("--project-dir", type=Path, default=Path.cwd())
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.execute:
        raise PermissionError("control training requires --execute")
    adaptive = args.adaptive_run.resolve()
    summary = cast(
        dict[str, Any], json.loads((adaptive / "summary.json").read_text(encoding="utf-8"))
    )
    if summary["condition"] != "ADAPTIVE":
        raise ValueError("paired controls require an ADAPTIVE run")
    config = load_config(adaptive / "resolved_config.yaml")
    plan = build_paired_control_plan(
        summary,
        total_steps=int(config["training"]["steps"]),
        minimum_gap_steps=int(config["matching"]["yoked_minimum_gap_steps"]),
        compute_relative_tolerance=float(config["matching"]["compute_relative_tolerance"]),
        search_samples=int(config["matching"]["yoked_search_samples"]),
        maximum_width=int(config["model"]["width_ladder"][-1]),
        hard_parameter_cap=int(config["model"]["hard_parameter_cap"]),
    )
    plan_path = adaptive / "control_plan.json"
    save_plan(plan, plan_path)
    project = args.project_dir.resolve()
    for condition in ("STATIC_SMALL", "STATIC_FINAL", "STATIC_COMPUTE", "YOKED_COMPUTE"):
        condition_config = {**config, "condition": condition}
        run = execute_supervised_experiment(
            condition_config,
            project,
            control_plan_path=plan_path if condition != "STATIC_SMALL" else None,
        )
        print(f"completed {condition}: {run}")


if __name__ == "__main__":
    main()
