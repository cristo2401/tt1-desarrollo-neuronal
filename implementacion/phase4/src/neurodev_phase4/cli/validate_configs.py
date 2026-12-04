"""Valida la configuración congelada de Phase 4 sin ejecutar evolución neuronal."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, cast

from omegaconf import OmegaConf

BASELINES = {
    "P3_FIXED",
    "GENOME_NEUTRAL",
    "GENOME_PERTURBED",
    "RANDOM_GENOME_SEARCH",
    "EVOLVED_DEV",
    "EVOLVED_LEARN",
    "EVOLVED_JOINT",
    "SINGLE_POP",
    "ISLANDS_NO_MIGRATION",
    "ISLANDS_MIGRATION",
    "ISLANDS_QD_ARCHIVE",
    "FIXED_SIGMA",
    "BLOCK_SIGMA",
    "SELF_ADAPTIVE_SIGMA",
}
EXPERIMENTS = {f"P4-EXP-{index:02d}" for index in range(1, 11)}
FORBIDDEN = {
    "PPO",
    "self-play",
    "opponents",
    "crossover",
    "Lamarckian inheritance",
    "selective weight inheritance",
    "mentors",
    "teams",
    "communication",
    "clans",
}


def validate_configs(config_dir: Path) -> dict[str, object]:
    paths = sorted(config_dir.rglob("*.yaml"))
    if not paths:
        raise FileNotFoundError(f"no YAML configs under {config_dir}")
    payloads = {path: _load(path) for path in paths}
    frozen_path = config_dir / "frozen_phase4.yaml"
    frozen = payloads[frozen_path]
    _expect(frozen["phase"] == "P4_GENOTYPE_ISLAND_EVOLUTION", "phase ID")
    _expect(
        frozen["input_gate"] == "G2_IMPLEMENTATION_READY_EXPERIMENTAL_PENDING",
        "G2 must not be claimed as experimentally approved",
    )
    _expect(
        frozen["output_gate"] == "G3_NOT_EVALUATED_REQUIRES_TRAINING",
        "G3 must remain pending",
    )
    genome = frozen["genome"]
    _expect(genome["dimensions"] == 64, "genome dimension")
    _expect(genome["block_dimensions"] == _blocks(), "genome block partition")
    _expect(genome["active_blocks"] == ["development", "learn"], "active blocks")
    population = frozen["population"]
    _expect(population["size"] == 16, "population size")
    _expect(population["islands"] == 4, "island count")
    _expect(population["organisms_per_island"] == 4, "island size")
    _expect(population["generations"] == 20, "generation count")
    _expect(frozen["crossover"]["enabled"] is False, "crossover must be disabled")
    _expect(frozen["migration"]["interval_generations"] == 5, "migration interval")
    _expect(frozen["migration"]["replace_local_elite"] is False, "elite protection")
    _expect(frozen["evaluation"]["test_partition_sealed"] is True, "sealed test")
    _expect(frozen["evaluation"]["meta_probe_generations"] == [0, 5, 10, 20], "meta")
    _expect(frozen["resources"]["hard_parameter_cap"] == 1_500_000, "hard cap")
    _expect(set(frozen["forbidden"]) == FORBIDDEN, "forbidden mechanisms")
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
        "g3_status": frozen["output_gate"],
    }


def _blocks() -> dict[str, int]:
    return {"development": 24, "learn": 20, "mutation": 8, "resource": 12}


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
        raise ValueError(f"{path}: validation device must be cpu")


def _expect(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-dir", type=Path, default=Path("configs"))
    args = parser.parse_args()
    print(
        json.dumps(
            validate_configs(args.config_dir), ensure_ascii=False, sort_keys=True, indent=2
        )
    )


if __name__ == "__main__":
    main()
