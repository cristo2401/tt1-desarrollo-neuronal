"""Validate every canonical Phase 2 YAML without executing an experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, cast

from omegaconf import OmegaConf

from neurodev_phase2.development.actions import StructuralAction


def validate_config_file(path: Path) -> dict[str, Any]:
    payload = cast(dict[str, Any], OmegaConf.to_container(OmegaConf.load(path), resolve=True))
    runtime = cast(dict[str, Any], payload.get("runtime", {}))
    training_enabled = payload.get("training_enabled", runtime.get("training_enabled"))
    device = payload.get("device", runtime.get("device"))
    if training_enabled is not False:
        raise ValueError(f"{path}: training_enabled must remain false")
    if device is not None and device != "cpu":
        raise ValueError(f"{path}: canonical no-training configs must use CPU")
    structural = cast(dict[str, Any], payload.get("structural", {}))
    hard_cap = int(
        payload.get(
            "max_parameters",
            payload.get(
                "hard_parameter_cap",
                structural.get("hard_parameter_cap", 1_500_000),
            ),
        )
    )
    if hard_cap != 1_500_000:
        raise ValueError(f"{path}: hard parameter cap must be 1,500,000")
    if "shadow_split" in payload and payload["shadow_split"] != "validation":
        raise ValueError(f"{path}: shadow split must be validation")
    action_value = payload.get("action")
    if action_value is not None:
        action = StructuralAction(str(action_value))
        if action is StructuralAction.WIDEN:
            if int(payload["new_width"]) <= int(payload.get("old_width", 0)):
                raise ValueError(f"{path}: WIDEN must increase width")
            if "target_module" not in payload:
                raise ValueError(f"{path}: WIDEN requires target_module")
        elif action is StructuralAction.ADD_BLOCK:
            if payload.get("block_type") != "ResidualMLPBlock":
                raise ValueError(f"{path}: only ResidualMLPBlock is allowed")
        elif action is StructuralAction.PRUNE and "prune_kind" not in payload:
            raise ValueError(f"{path}: PRUNE requires prune_kind")
    return {
        "path": str(path),
        "config_kind": "action" if action_value is not None else "control",
        "action": action_value,
        "status": "VALIDATED_NOT_EXECUTED",
    }


def validate_config_tree(config_dir: Path) -> list[dict[str, Any]]:
    paths = sorted(config_dir.rglob("*.yaml"))
    if not paths:
        raise FileNotFoundError(f"no YAML configs found in {config_dir}")
    return [validate_config_file(path) for path in paths]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-dir", type=Path, required=True)
    args = parser.parse_args()
    report = {
        "status": "VALIDATED_NOT_EXECUTED",
        "training_executed": False,
        "configs": validate_config_tree(args.config_dir),
    }
    print(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
