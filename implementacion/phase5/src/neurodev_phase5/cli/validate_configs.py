"""Valida la configuración congelada de Phase 5 sin ejecutar entrenamiento."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, cast

from omegaconf import OmegaConf

BASELINES = {
    "STATIC_SMALL",
    "STATIC_LARGE",
    "STATIC_REPLAY",
    "EWC_STATIC",
    "PROGRESSIVE_TASK_AWARE",
    "DEN_ADAPTED",
    "P4_HOMOGENEOUS",
    "HETERO_ALL_ACTIVE",
    "HETERO_RANDOM_ROUTE",
    "HETERO_TASK_ORACLE",
    "HETERO_CONTEXT_ROUTE",
    "P5_FULL_EVOLVED",
}
EXPERIMENTS = {f"P5-EXP-{index:02d}" for index in range(1, 11)}


def validate_configs(config_dir: Path) -> dict[str, object]:
    paths = sorted(config_dir.rglob("*.yaml"))
    if not paths:
        raise FileNotFoundError(f"no configs under {config_dir}")
    payloads = {path: _load(path) for path in paths}
    frozen = payloads[config_dir / "frozen_phase5.yaml"]
    _expect(frozen["phase"] == "P5_HETEROGENEOUS_ROUTING_CL", "phase ID")
    _expect(
        frozen["input_gate"] == "G3_IMPLEMENTATION_READY_EXPERIMENTAL_PENDING",
        "G3 must not be claimed as experimentally approved",
    )
    _expect(
        frozen["internal_checkpoint"]
        == "P5_ANATOMICAL_DIVERGENCE_NOT_EVALUATED_REQUIRES_TRAINING",
        "P5 checkpoint must remain pending",
    )
    genome = frozen["genome"]
    _expect(genome["previous_dimensions_unchanged"] == 64, "P4 dimensions")
    _expect(genome["module_dimensions"] == 8, "module genes")
    _expect(genome["routing_dimensions"] == 8, "routing genes")
    _expect(genome["total_dimensions"] == 80, "GenomeSchema v2 dimensions")
    routing = frozen["routing"]
    _expect(routing["primary_condition"] == "ROUTE_CONTEXTUAL", "primary routing")
    _expect(routing["task_id_contextual"] is False, "contextual task ID leakage")
    _expect(routing["primary_top_k"] == 1, "primary top-k")
    _expect(routing["max_route_groups"] == 3, "route group cap")
    _expect(routing["max_branches_per_group"] == 4, "branch cap")
    _expect(frozen["hard_parameter_cap"] == 1_500_000, "hard parameter cap")
    _expect(frozen["crossover"]["enabled"] is False, "crossover")
    _expect(frozen["evaluation"]["test_partition_sealed"] is True, "sealed test")
    baselines = payloads[config_dir / "baselines" / "conditions.yaml"]
    _expect({item["id"] for item in baselines["conditions"]} == BASELINES, "baselines")
    registry = payloads[config_dir / "experiments" / "registry.yaml"]
    _expect({item["id"] for item in registry["experiments"]} == EXPERIMENTS, "experiments")
    for path, payload in payloads.items():
        _validate_safe_execution(path, payload)
    return {
        "status": "PASSED",
        "scope": "CONFIGURATION_ONLY_NO_TRAINING",
        "validated_files": len(paths),
        "training_enabled": False,
        "device": "cpu",
        "input_gate": frozen["input_gate"],
        "checkpoint": frozen["internal_checkpoint"],
    }


def _load(path: Path) -> dict[str, Any]:
    payload = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    if not isinstance(payload, dict):
        raise TypeError(f"{path}: top-level YAML must be a mapping")
    return cast(dict[str, Any], payload)


def _validate_safe_execution(path: Path, value: object, key: str = "") -> None:
    if isinstance(value, dict):
        for child_key, child in value.items():
            _validate_safe_execution(path, child, str(child_key))
    elif isinstance(value, list):
        for child in value:
            _validate_safe_execution(path, child, key)
    elif key == "training_enabled" and value is not False:
        raise ValueError(f"{path}: training_enabled must be false")
    elif key == "device" and value != "cpu":
        raise ValueError(f"{path}: validation device must be CPU")


def _expect(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-dir", type=Path, default=Path("configs"))
    args = parser.parse_args()
    print(json.dumps(validate_configs(args.config_dir), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
