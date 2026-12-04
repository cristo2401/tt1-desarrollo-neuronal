"""Campaña 5.87 reutilizando exactamente el régimen temporal congelado en 5.86."""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import torch
from neurodev_phase365.data import FamilyDataset
from neurodev_phase586.campaign import (
    DEFAULT_CONFIG,
    RL_ENVIRONMENTS,
    CampaignConfig,
    _frozen_inference,
    _new_optimizer,
    _seed_everything,
    _train_rl,
    _train_supervised,
)
from neurodev_phase586.data import SUPERVISED_FAMILIES
from torch import Tensor

from neurodev_phase587.models import (
    Condition,
    FamilySpec,
    StableCompartmentalOrganism,
    initialize_organism,
)


def _load_families(data_root: Path) -> dict[str, FamilyDataset]:
    return {
        name: FamilyDataset.load(name, data_root / name / "manifest.json")
        for name in SUPERVISED_FAMILIES
    }


def _family_specs(families: dict[str, FamilyDataset]) -> list[FamilySpec]:
    specs = [
        FamilySpec(
            name,
            families[name].input_features,
            families[name].classes,
            families[name].partitions.manifest.domain,
        )
        for name in SUPERVISED_FAMILIES
    ]
    specs.extend(
        (
            FamilySpec("cartpole", 4, 2, "reinforcement_learning"),
            FamilySpec("acrobot", 6, 3, "reinforcement_learning"),
        )
    )
    return specs


def _run_sequence(
    model: StableCompartmentalOrganism,
    families: dict[str, FamilyDataset],
    seed: int,
    config: CampaignConfig,
    device: torch.device,
    *,
    recovery: bool,
) -> list[dict[str, Any]]:
    duck_model = cast(Any, model)
    optimizer = _new_optimizer(duck_model, config)
    supervised_steps = config.recovery_supervised_steps if recovery else config.supervised_steps
    rl_steps = config.recovery_rl_vector_steps if recovery else config.rl_vector_steps
    results: list[dict[str, Any]] = []
    for index, family_name in enumerate(SUPERVISED_FAMILIES):
        results.append(
            _train_supervised(
                duck_model,
                families[family_name],
                supervised_steps[index],
                seed + index * 10_000,
                optimizer,
                config,
                device,
                checkpoint_split="development",
                enable_homeostasis=not recovery,
            )
        )
    for index, family_name in enumerate(RL_ENVIRONMENTS):
        results.append(
            _train_rl(
                duck_model,
                family_name,
                rl_steps[index],
                seed + (index + 4) * 10_000,
                optimizer,
                config,
                device,
                enable_homeostasis=not recovery,
            )
        )
    return results


def _fixed_inference(
    model: StableCompartmentalOrganism,
    families: dict[str, FamilyDataset],
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    return _frozen_inference(cast(Any, model), families, seed, device)


def run_lifetime(
    *,
    seed: int,
    condition: Condition,
    source_checkpoint: Path,
    data_root: Path,
    output_path: Path,
    device: torch.device,
    config: CampaignConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    _seed_everything(seed)
    families = _load_families(data_root)
    model = initialize_organism(_family_specs(families), condition, source_checkpoint, seed, device)
    started = time.perf_counter()
    pass_1 = _run_sequence(model, families, seed, config, device, recovery=False)
    pass_2 = _fixed_inference(model, families, seed, device)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = output_path.with_suffix(".pt")
    torch.save(
        {
            "schema": "phase5.87-checkpoint-v1",
            "seed": seed,
            "condition": condition.value,
            "model_state_dict": model.state_dict(),
            "branch_active": model.branch_active,
            "branch_domains": model.branch_domains,
            "families": [asdict(item) for item in model.family_specs.values()],
        },
        checkpoint,
    )
    result: dict[str, Any] = {
        "schema": "phase5.87-lifetime-v1",
        "seed": seed,
        "condition": condition.value,
        "source_checkpoint": str(source_checkpoint),
        "pass_1_acquisition": pass_1,
        "pass_2_frozen_inference": pass_2,
        "summary": {
            "source_acquisition_auc": statistics.mean(row["auc"] for row in pass_1[:2]),
            "held_out_adaptation_auc": statistics.mean(row["auc"] for row in pass_1[2:]),
            "frozen_source_retention": statistics.mean(
                pass_2["scores"][family] for family in ("text20", "har")
            ),
            "frozen_all_score": statistics.mean(pass_2["scores"].values()),
        },
        "architecture": model.architecture(),
        "wall_seconds": time.perf_counter() - started,
        "official_test_loaded": False,
        "controller_updates": 0,
        "checkpoint": str(checkpoint),
    }
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _fresh_recovery_pair(
    checkpoint: Path,
    families: dict[str, FamilyDataset],
    source_checkpoint: Path,
    seed: int,
    device: torch.device,
) -> tuple[StableCompartmentalOrganism, StableCompartmentalOrganism]:
    payload = cast(dict[str, Any], torch.load(checkpoint, map_location="cpu", weights_only=True))
    inherited = initialize_organism(
        _family_specs(families),
        Condition.CANONICAL_COMPARTMENTAL,
        source_checkpoint,
        seed,
        device,
    )
    reset = initialize_organism(
        _family_specs(families),
        Condition.CANONICAL_COMPARTMENTAL,
        source_checkpoint,
        seed,
        device,
    )
    if inherited.genome is None or reset.genome is None:
        raise RuntimeError("compartment recovery requires a genome")
    final_state = cast(dict[str, Tensor], payload["model_state_dict"])
    gene_state = {
        name.removeprefix("genome."): value
        for name, value in final_state.items()
        if name.startswith("genome.")
    }
    inherited.genome.load_state_dict(gene_state)
    reset_parameters = dict(reset.named_parameters())
    for name, parameter in inherited.named_parameters():
        if not name.startswith("genome."):
            parameter.data.copy_(reset_parameters[name].data)
    return inherited, reset


def run_recovery(
    *,
    seed: int,
    lifetime_checkpoint: Path,
    source_checkpoint: Path,
    data_root: Path,
    output_path: Path,
    device: torch.device,
    config: CampaignConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    _seed_everything(seed + 900_000)
    families = _load_families(data_root)
    inherited, reset = _fresh_recovery_pair(
        lifetime_checkpoint,
        families,
        source_checkpoint,
        seed + 900_000,
        device,
    )
    inherited_rows = _run_sequence(
        inherited, families, seed + 900_000, config, device, recovery=True
    )
    reset_rows = _run_sequence(reset, families, seed + 900_000, config, device, recovery=True)
    effects = {
        inherited_row["family"]: inherited_row["auc"] - reset_row["auc"]
        for inherited_row, reset_row in zip(inherited_rows, reset_rows, strict=True)
    }
    result: dict[str, Any] = {
        "schema": "phase5.87-recovery-v1",
        "seed": seed,
        "intervention": "learned compartments versus neutral compartments; stable substrate matched",
        "conditions": {
            "FRESH_BODY_LEARNED_COMPARTMENTS": inherited_rows,
            "FRESH_BODY_RESET_COMPARTMENTS": reset_rows,
        },
        "paired_auc_effects": effects,
        "mean_paired_auc_effect": statistics.mean(effects.values()),
        "official_test_loaded": False,
        "controller_updates": 0,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def source_seed(seed: int) -> int:
    return 8601 + (seed - 8801)


def run_campaign_subset(
    *,
    seeds: tuple[int, ...],
    source_root: Path,
    data_root: Path,
    output_root: Path,
    device: torch.device,
) -> dict[str, Any]:
    completed = 0
    for seed in seeds:
        source = source_root / f"{source_seed(seed)}_DUAL.pt"
        for condition in Condition:
            output = output_root / "lifetimes" / f"{seed}_{condition.value}.json"
            if not (output.exists() and output.with_suffix(".pt").exists()):
                run_lifetime(
                    seed=seed,
                    condition=condition,
                    source_checkpoint=source,
                    data_root=data_root,
                    output_path=output,
                    device=device,
                )
            completed += 1
    return {"status": "SUBSET_COMPLETE", "lifetimes": completed, "seeds": seeds}


def run_recovery_subset(
    *,
    seeds: tuple[int, ...],
    source_root: Path,
    data_root: Path,
    output_root: Path,
    device: torch.device,
) -> dict[str, Any]:
    completed = 0
    for seed in seeds:
        output = output_root / "recovery" / f"{seed}_COMPARTMENTS.json"
        if not output.exists():
            run_recovery(
                seed=seed,
                lifetime_checkpoint=output_root
                / "lifetimes"
                / f"{seed}_{Condition.CANONICAL_COMPARTMENTAL.value}.pt",
                source_checkpoint=source_root / f"{source_seed(seed)}_DUAL.pt",
                data_root=data_root,
                output_path=output,
                device=device,
            )
        completed += 1
    return {"status": "RECOVERY_SUBSET_COMPLETE", "recoveries": completed}


__all__ = [
    "run_campaign_subset",
    "run_lifetime",
    "run_recovery",
    "run_recovery_subset",
]
