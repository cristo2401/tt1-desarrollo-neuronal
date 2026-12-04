"""Ejecuta y registra la campaña canónica multidominio, con reanudación segura."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, cast

from neurodev_phase35.control.plans import build_paired_control_plan, save_plan
from neurodev_phase35.experiments.rl_runner import execute_rl_experiment
from neurodev_phase35.experiments.runner import load_config
from neurodev_phase35.experiments.supervised_runner import execute_supervised_experiment

SCENARIOS = ("text20", "har", "k49lt", "cifar100", "cartpole", "acrobot")
RL_SCENARIOS = {"cartpole", "acrobot"}
CONTROL_CONDITIONS = ("STATIC_SMALL", "STATIC_FINAL", "STATIC_COMPUTE", "YOKED_COMPUTE")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, default=Path.cwd())
    parser.add_argument("--scenario", choices=(*SCENARIOS, "all"), required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[4101, 4102, 4103, 4104, 4105])
    parser.add_argument(
        "--registry",
        type=Path,
        default=Path("artifacts/multidomain/canonical_registry.json"),
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.execute:
        raise PermissionError("canonical suite requires --execute")
    project = args.project_dir.resolve()
    registry_path = _resolve(project, args.registry)
    registry = _load_registry(registry_path)
    scenarios = SCENARIOS if args.scenario == "all" else (args.scenario,)
    for scenario in scenarios:
        for seed in args.seeds:
            _execute_pair(project, scenario, seed, registry_path, registry, args.resume)
    print(f"canonical registry: {registry_path}")


def _execute_pair(
    project: Path,
    scenario: str,
    seed: int,
    registry_path: Path,
    registry: dict[str, Any],
    resume: bool,
    *,
    device: str | None = None,
    runs_dir: Path | None = None,
    adaptive_only: bool = False,
) -> None:
    config_path = project / "configs" / "multidomain" / f"{scenario}.yaml"
    config = load_config(config_path, (f"runtime.seed={seed}",))
    if device is not None:
        config["runtime"]["device"] = device
    if runs_dir is not None:
        config["logging"]["runs_dir"] = str(runs_dir)
    adaptive_key = _key(scenario, seed, "ADAPTIVE")
    adaptive_dir = _registered_run(project, registry, adaptive_key) if resume else None
    if adaptive_dir is None:
        adaptive_config = {**config, "condition": "ADAPTIVE"}
        adaptive_dir = _execute(adaptive_config, project, scenario, None)
        _register(registry_path, registry, scenario, seed, "ADAPTIVE", adaptive_dir)
    if adaptive_only:
        return
    summary = cast(
        dict[str, Any],
        json.loads((adaptive_dir / "summary.json").read_text(encoding="utf-8")),
    )
    plan_path = adaptive_dir / "control_plan.json"
    if not plan_path.is_file():
        plan = build_paired_control_plan(
            summary,
            total_steps=int(config["training"]["steps"]),
            minimum_gap_steps=int(config["matching"]["yoked_minimum_gap_steps"]),
            compute_relative_tolerance=float(config["matching"]["compute_relative_tolerance"]),
            search_samples=int(config["matching"]["yoked_search_samples"]),
            maximum_width=int(config["model"]["width_ladder"][-1]),
            hard_parameter_cap=int(config["model"]["hard_parameter_cap"]),
        )
        save_plan(plan, plan_path)
    for condition in CONTROL_CONDITIONS:
        key = _key(scenario, seed, condition)
        if resume and _registered_run(project, registry, key) is not None:
            continue
        condition_config = {**config, "condition": condition}
        control_plan = plan_path if condition != "STATIC_SMALL" else None
        run = _execute(condition_config, project, scenario, control_plan)
        _register(registry_path, registry, scenario, seed, condition, run)


def _execute(
    config: dict[str, Any], project: Path, scenario: str, plan: Path | None
) -> Path:
    if scenario in RL_SCENARIOS:
        return execute_rl_experiment(config, project, control_plan_path=plan)
    return execute_supervised_experiment(config, project, control_plan_path=plan)


def _register(
    path: Path,
    registry: dict[str, Any],
    scenario: str,
    seed: int,
    condition: str,
    run: Path,
) -> None:
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    registry.setdefault("runs", {})[_key(scenario, seed, condition)] = {
        "scenario": scenario,
        "seed": seed,
        "condition": condition,
        "run_id": summary["run_id"],
        "run_dir": str(run.resolve()),
        "summary_sha256": _sha256(run / "summary.json"),
    }
    registry["schema_version"] = "3.5.1"
    registry["canonical_seeds"] = [4101, 4102, 4103, 4104, 4105]
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(registry, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _registered_run(
    project: Path, registry: dict[str, Any], key: str
) -> Path | None:
    entry = cast(dict[str, Any], registry.get("runs", {})).get(key)
    if not isinstance(entry, dict):
        return None
    path = _resolve(project, Path(str(entry["run_dir"])))
    if not (path / "summary.json").is_file() or not (path / "final.pt").is_file():
        return None
    if _sha256(path / "summary.json") != entry["summary_sha256"]:
        raise ValueError(f"registered summary changed for {key}")
    return path


def _load_registry(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"schema_version": "3.5.1", "runs": {}}
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def _key(scenario: str, seed: int, condition: str) -> str:
    return f"{scenario}:{seed}:{condition}"


def _resolve(project: Path, path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (project / path).resolve()


def _sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    main()
