"""Valida contratos congelados y separa los protocolos entrenables autorizados."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, cast

from omegaconf import OmegaConf

LIFECYCLE = ["BIRTH", "IMMATURE", "MATURE", "DORMANT", "DEAD"]
ACTIONS = [
    "NOOP",
    "WIDEN",
    "ADD_BLOCK",
    "MARK_DORMANT",
    "REACTIVATE",
    "PRUNE_COMPACT",
]
BASELINES = {
    "STATIC_IDENTITY",
    "DYNAMIC_SCHEDULED",
    "DYNAMIC_REACTIVE_RAW",
    "HOMEOSTATIC_DEV",
    "STATIC_REGULATED",
    "FULL_ORGANISM_P3",
}
ABLATIONS = {
    "NO_MATURATION_PROTECTION",
    "NO_CAUSAL_IMPORTANCE",
    "NO_INTERMEDIATE_DORMANCY",
    "NO_HYSTERESIS_COOLDOWN",
    "NO_REPLAY_CONTROL",
    "NO_SAMPLE_WEIGHTING",
    "NO_LR_CONTROL",
}


def validate_configs(config_dir: Path) -> dict[str, object]:
    paths = sorted(config_dir.rglob("*.yaml"))
    if not paths:
        raise FileNotFoundError(f"no YAML configs under {config_dir}")
    payloads = {path: _load(path) for path in paths}
    frozen_path = config_dir / "frozen_phase3.yaml"
    if frozen_path not in payloads:
        raise FileNotFoundError(frozen_path)
    frozen = payloads[frozen_path]
    _expect(frozen["phase"] == "P3_INDIVIDUAL_ORGANISM", "phase ID changed")
    _expect(
        frozen["input_gate"] == "G1_APPROVED",
        "Phase 3 requires the approved G1 input gate",
    )
    _expect(frozen["lifecycle"] == LIFECYCLE, "lifecycle states changed")
    _expect(frozen["development_actions"] == ACTIONS, "action space changed")
    _expect(frozen["learning_regulator"]["lr_multiplier"] == [0.5, 2.0], "LR range")
    _expect(frozen["learning_regulator"]["replay_ratio"] == [0.0, 0.5], "replay range")
    _expect(frozen["learning_regulator"]["sample_weights"] == [0.25, 4.0], "weight range")
    _expect(frozen["replay_capacity"] == 500, "replay capacity changed")
    _expect(frozen["development_interval"]["minimum"] == 250, "K_dev minimum")
    _expect(frozen["development_interval"]["default"] == 500, "K_dev default")
    _expect(frozen["development_interval"]["maximum"] == 1000, "K_dev maximum")
    _expect(frozen["diagnostic_interval"] == [50, 250], "diagnostic interval")
    _expect(frozen["hard_parameter_cap"] == 1_500_000, "hard cap changed")
    _expect(frozen["execution"]["training_enabled"] is False, "training must be off")
    _expect(frozen["execution"]["device"] == "cpu", "validation must use CPU")

    baselines = payloads[config_dir / "baselines" / "conditions.yaml"]
    _expect({item["id"] for item in baselines["conditions"]} == BASELINES, "baselines")
    ablations = payloads[config_dir / "ablations" / "minimal.yaml"]
    _expect(set(ablations["ablations"]) == ABLATIONS, "minimum ablations")
    training_dir = config_dir / "training"
    frozen_payloads = {
        path: payload for path, payload in payloads.items() if training_dir not in path.parents
    }
    training_payloads = {
        path: payload for path, payload in payloads.items() if training_dir in path.parents
    }
    for path, payload in frozen_payloads.items():
        _validate_no_training_or_test(path, payload)
    for path, payload in training_payloads.items():
        _validate_training_protocol(path, payload)
    return {
        "status": "PASSED",
        "validated_files": len(paths),
        "frozen_training_enabled": False,
        "training_protocols": len(training_payloads),
        "input_gate": frozen["input_gate"],
    }


def _load(path: Path) -> dict[str, Any]:
    payload = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    if not isinstance(payload, dict):
        raise TypeError(f"{path}: top-level YAML must be a mapping")
    return cast(dict[str, Any], payload)


def _validate_no_training_or_test(path: Path, value: object, key: str = "") -> None:
    if isinstance(value, dict):
        for child_key, child in value.items():
            if child_key == "trained_protocols":
                continue
            _validate_no_training_or_test(path, child, str(child_key))
    elif isinstance(value, list):
        for child in value:
            _validate_no_training_or_test(path, child, key)
    elif key == "training_enabled" and value is not False:
        raise ValueError(f"{path}: training_enabled must be false")
    elif key == "device" and value != "cpu":
        raise ValueError(f"{path}: device must be cpu")
    elif key in {"split", "probe_split"} and isinstance(value, str):
        if "test" in value.lower():
            raise ValueError(f"{path}: test data cannot be used for validation/probes")


def _validate_training_protocol(path: Path, payload: dict[str, Any]) -> None:
    _expect(payload["runtime"]["training_enabled"] is True, f"{path}: training not enabled")
    _expect(payload["runtime"]["device"] in {"cpu", "cuda"}, f"{path}: invalid device")
    _expect(
        250 <= int(payload["training"]["development_interval"]) <= 1000,
        f"{path}: development interval",
    )
    _expect(
        50 <= int(payload["training"]["diagnostic_interval"]) <= 250,
        f"{path}: diagnostic interval",
    )
    _expect(
        payload["vram_contract"]["minimum_free_reserve_gib"] >= 8.0,
        f"{path}: VRAM reserve",
    )


def _expect(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-dir", type=Path, default=Path("configs"))
    args = parser.parse_args()
    report = validate_configs(args.config_dir)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
