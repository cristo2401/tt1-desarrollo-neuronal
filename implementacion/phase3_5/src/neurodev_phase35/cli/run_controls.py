"""Genera y ejecuta los cuatro controles pareados de un run ADAPTIVE terminado."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from neurodev_phase35.control.plans import build_paired_control_plan, save_plan
from neurodev_phase35.experiments.runner import execute_experiment, load_config, validate_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--adaptive-run", type=Path, required=True)
    parser.add_argument("--project-dir", type=Path, default=Path.cwd())
    parser.add_argument(
        "--conditions",
        nargs="+",
        choices=("STATIC_SMALL", "STATIC_FINAL", "STATIC_COMPUTE", "YOKED_COMPUTE"),
        default=("STATIC_SMALL", "STATIC_FINAL", "STATIC_COMPUTE", "YOKED_COMPUTE"),
    )
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    project = args.project_dir.resolve()
    summary_path = args.adaptive_run.resolve() / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary["condition"] != "ADAPTIVE" or summary["status"] != "COMPLETED":
        raise ValueError("paired controls require a completed ADAPTIVE summary")
    config = load_config(args.config, (f"runtime.seed={summary['seed']}",))
    validate_config(config)
    plan = build_paired_control_plan(
        summary,
        total_steps=int(config["training"]["steps"]),
        minimum_gap_steps=int(config["matching"]["yoked_minimum_gap_steps"]),
        compute_relative_tolerance=float(config["matching"]["compute_relative_tolerance"]),
        search_samples=int(config["matching"]["yoked_search_samples"]),
        maximum_width=max(int(item) for item in config["model"]["width_ladder"]),
        hard_parameter_cap=int(config["model"]["hard_parameter_cap"]),
    )
    plan_path = project / str(config["logging"]["artifacts_dir"]) / "control_plans" / (
        f"seed_{plan.seed}.json"
    )
    if not args.execute:
        print(json.dumps({"status": "VALIDATED", "plan": plan.to_dict()}, indent=2))
        return
    save_plan(plan, plan_path)
    completed: dict[str, str] = {}
    for condition in args.conditions:
        condition_config = load_config(
            args.config,
            (f"runtime.seed={plan.seed}", f"condition={condition}"),
        )
        run_dir = execute_experiment(
            condition_config,
            project,
            control_plan_path=plan_path,
        )
        completed[condition] = str(run_dir)
    print(
        json.dumps(
            {"status": "CONTROLS_COMPLETED", "plan": str(plan_path), "runs": completed},
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
