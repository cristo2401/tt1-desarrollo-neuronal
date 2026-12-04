"""Registro de candidatos y orquestación reanudable de Phase 5.8."""

from __future__ import annotations

import json
import statistics
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import torch
from neurodev_phase55.trial_bank import TrialRecord

from neurodev_phase58.campaign import (
    ConditionSpec,
    GeneticTrainingConfig,
    GeneticTrainingMode,
    LifetimeConfig,
    RecoveryCondition,
    discovery_score,
    run_lifetime,
    run_recovery,
)
from neurodev_phase58.genome import GenomeKind, GenomeSpec

DISCOVERY_SEEDS: tuple[int, ...] = (8801, 8802, 8803)
CANONICAL_SEEDS: tuple[int, ...] = tuple(range(8501, 8513))
HISTORIES: tuple[str, ...] = ("local", "temporal", "relational")


def _training(mode: GeneticTrainingMode) -> GeneticTrainingConfig:
    return GeneticTrainingConfig(mode=mode)


def candidate_registry() -> dict[str, ConditionSpec]:
    candidates = (
        ConditionSpec(
            "FAST_HEAD_DUAL",
            GenomeSpec(GenomeKind.FAST_HEAD, output_scale=0.6),
            _training(GeneticTrainingMode.DUAL),
        ),
        ConditionSpec(
            "FAST_HEAD_CONSOLIDATED",
            GenomeSpec(GenomeKind.FAST_HEAD, output_scale=0.6),
            _training(GeneticTrainingMode.CONSOLIDATED),
        ),
        ConditionSpec(
            "LR4_DUAL",
            GenomeSpec(GenomeKind.LOW_RANK_RESIDUAL, rank=4, output_scale=0.6),
            _training(GeneticTrainingMode.DUAL),
        ),
        ConditionSpec(
            "LR4_CONSOLIDATED",
            GenomeSpec(GenomeKind.LOW_RANK_RESIDUAL, rank=4, output_scale=0.6),
            _training(GeneticTrainingMode.CONSOLIDATED),
        ),
        ConditionSpec(
            "LR8_DUAL",
            GenomeSpec(GenomeKind.LOW_RANK_RESIDUAL, rank=8, output_scale=0.6),
            _training(GeneticTrainingMode.DUAL),
        ),
        ConditionSpec(
            "LR8_CONSOLIDATED",
            GenomeSpec(GenomeKind.LOW_RANK_RESIDUAL, rank=8, output_scale=0.6),
            _training(GeneticTrainingMode.CONSOLIDATED),
        ),
        ConditionSpec(
            "ATT4_DUAL",
            GenomeSpec(GenomeKind.ATTENTION, slots=4, output_scale=0.6),
            _training(GeneticTrainingMode.DUAL),
        ),
        ConditionSpec(
            "ATT4_CONSOLIDATED",
            GenomeSpec(GenomeKind.ATTENTION, slots=4, output_scale=0.6),
            _training(GeneticTrainingMode.CONSOLIDATED),
        ),
        ConditionSpec(
            "ATT8_DUAL",
            GenomeSpec(GenomeKind.ATTENTION, slots=8, output_scale=0.6),
            _training(GeneticTrainingMode.DUAL),
        ),
        ConditionSpec(
            "ATT8_CONSOLIDATED",
            GenomeSpec(GenomeKind.ATTENTION, slots=8, output_scale=0.6),
            _training(GeneticTrainingMode.CONSOLIDATED),
        ),
        ConditionSpec(
            "AR4S4_CONSOLIDATED_04",
            GenomeSpec(
                GenomeKind.ATTENTION_RESIDUAL,
                rank=4,
                slots=4,
                output_scale=0.4,
            ),
            _training(GeneticTrainingMode.CONSOLIDATED),
        ),
        ConditionSpec(
            "AR8S8_JOINT_06",
            GenomeSpec(
                GenomeKind.ATTENTION_RESIDUAL,
                rank=8,
                slots=8,
                output_scale=0.6,
            ),
            _training(GeneticTrainingMode.JOINT),
        ),
        ConditionSpec(
            "AR8S8_DUAL_06",
            GenomeSpec(
                GenomeKind.ATTENTION_RESIDUAL,
                rank=8,
                slots=8,
                output_scale=0.6,
            ),
            _training(GeneticTrainingMode.DUAL),
        ),
        ConditionSpec(
            "AR8S8_CONSOLIDATED_06",
            GenomeSpec(
                GenomeKind.ATTENTION_RESIDUAL,
                rank=8,
                slots=8,
                output_scale=0.6,
            ),
            _training(GeneticTrainingMode.CONSOLIDATED),
        ),
        ConditionSpec(
            "AR12S8_CONSOLIDATED_06",
            GenomeSpec(
                GenomeKind.ATTENTION_RESIDUAL,
                rank=12,
                slots=8,
                output_scale=0.6,
            ),
            _training(GeneticTrainingMode.CONSOLIDATED),
        ),
        ConditionSpec(
            "NO_GENOME",
            GenomeSpec(GenomeKind.NONE, output_scale=0.0),
            _training(GeneticTrainingMode.JOINT),
        ),
    )
    return {candidate.name: candidate for candidate in candidates}


def _condition_json(condition: ConditionSpec) -> dict[str, Any]:
    return {
        "name": condition.name,
        "genome": {**asdict(condition.genome), "kind": condition.genome.kind.value},
        "training": {
            **asdict(condition.training),
            "mode": condition.training.mode.value,
        },
    }


def _condition_from_json(raw: dict[str, Any]) -> ConditionSpec:
    raw_genome = dict(raw["genome"])
    raw_genome["kind"] = GenomeKind(raw_genome["kind"])
    raw_training = dict(raw["training"])
    raw_training["mode"] = GeneticTrainingMode(raw_training["mode"])
    return ConditionSpec(
        str(raw["name"]),
        GenomeSpec(**raw_genome),
        GeneticTrainingConfig(**raw_training),
    )


def run_discovery_campaign(
    *,
    controller_path: Path,
    reference_records: list[TrialRecord],
    output_root: Path,
    device: torch.device,
) -> dict[str, Any]:
    config = LifetimeConfig(
        tasks=6,
        steps_per_task=28,
        batch_size=128,
        replay_batch_size=48,
        evaluation_size=512,
        recovery_evaluation_size=768,
        training_partition="T_EVO_P5",
        evaluation_partition="T_EVO_P5",
    )
    rows: list[dict[str, Any]] = []
    for candidate in candidate_registry().values():
        for seed_index, seed in enumerate(DISCOVERY_SEEDS):
            output = output_root / "lifetimes" / f"{seed}_{candidate.name}.json"
            if output.exists() and output.with_suffix(".pt").exists():
                result = json.loads(output.read_text(encoding="utf-8"))
            else:
                result = run_lifetime(
                    condition=candidate,
                    seed=seed,
                    history=HISTORIES[seed_index % len(HISTORIES)],
                    controller_path=controller_path,
                    reference_records=reference_records,
                    config=config,
                    device=device,
                    output_path=output,
                )
            rows.append(
                {
                    "candidate": candidate.name,
                    "seed": seed,
                    "kind": candidate.genome.kind.value,
                    "mode": candidate.training.mode.value,
                    "acquisition": result["summary"]["mean_acquisition"],
                    "retention": result["summary"]["frozen_retention"],
                    "forgetting": result["summary"]["mean_forgetting"],
                    "body_fixed_genome_gap": result["causal_audit"][
                        "body_fixed_genome_gap"
                    ],
                    "genome_only_recovery_gap": result["causal_audit"][
                        "genome_only_recovery_gap"
                    ],
                    "genome_parameters": result["genome_parameters"],
                    "score": discovery_score(result),
                }
            )
    grouped: dict[str, dict[str, Any]] = {}
    for candidate_name, candidate in candidate_registry().items():
        selected = [row for row in rows if row["candidate"] == candidate_name]
        grouped[candidate_name] = {
            "candidate": _condition_json(candidate),
            "median_acquisition": statistics.median(row["acquisition"] for row in selected),
            "median_retention": statistics.median(row["retention"] for row in selected),
            "median_forgetting": statistics.median(row["forgetting"] for row in selected),
            "median_body_fixed_genome_gap": statistics.median(
                row["body_fixed_genome_gap"] for row in selected
            ),
            "median_genome_only_recovery_gap": statistics.median(
                row["genome_only_recovery_gap"] for row in selected
            ),
            "median_score": statistics.median(row["score"] for row in selected),
            "genome_parameters": selected[0]["genome_parameters"],
        }
    baseline_acquisition = grouped["NO_GENOME"]["median_acquisition"]
    eligible = [
        value
        for value in grouped.values()
        if value["candidate"]["genome"]["kind"] != GenomeKind.NONE.value
        and value["candidate"]["training"]["mode"]
        == GeneticTrainingMode.CONSOLIDATED.value
        and value["median_acquisition"] >= baseline_acquisition - 0.02
    ]
    if not eligible:
        raise RuntimeError("no acquisition-eligible consolidated genome")
    eligible.sort(
        key=lambda value: (
            -value["median_score"],
            -value["median_body_fixed_genome_gap"],
            -value["median_genome_only_recovery_gap"],
            value["genome_parameters"],
            value["candidate"]["name"],
        )
    )
    winner = eligible[0]
    alternate = next(
        value
        for value in eligible[1:]
        if value["candidate"]["genome"]["kind"]
        != winner["candidate"]["genome"]["kind"]
    )
    output_root.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "schema": "phase5.8-discovery-summary-v1",
        "status": "DISCOVERY_COMPLETE_SELECTION_FROZEN",
        "rows": rows,
        "grouped": grouped,
        "no_genome_median_acquisition": baseline_acquisition,
        "eligibility_floor": baseline_acquisition - 0.02,
        "winner": winner,
        "alternate": alternate,
        "official_test_loaded": False,
    }
    (output_root / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    selection = {
        "schema": "phase5.8-selection-freeze-v1",
        "status": "FROZEN_BEFORE_CANONICAL",
        "winner": winner,
        "alternate": alternate,
        "selection_rule": "preregistered consolidated-candidate score and tie breakers",
        "discovery_seeds": DISCOVERY_SEEDS,
        "canonical_seeds_unseen": CANONICAL_SEEDS,
        "official_test_loaded": False,
    }
    (output_root / "selection_freeze.json").write_text(
        json.dumps(selection, indent=2), encoding="utf-8"
    )
    return selection


def canonical_registry(selection_path: Path) -> dict[str, ConditionSpec]:
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    selected = _condition_from_json(selection["winner"]["candidate"])
    alternate = _condition_from_json(selection["alternate"]["candidate"])
    consolidated = replace(selected.training, mode=GeneticTrainingMode.CONSOLIDATED)
    conditions = (
        ConditionSpec("SELECTED_CONSOLIDATED", selected.genome, consolidated),
        ConditionSpec(
            "SELECTED_DUAL",
            selected.genome,
            replace(consolidated, mode=GeneticTrainingMode.DUAL),
        ),
        ConditionSpec(
            "SELECTED_JOINT",
            selected.genome,
            replace(consolidated, mode=GeneticTrainingMode.JOINT),
        ),
        ConditionSpec(
            "SELECTED_RESET_EACH_TASK",
            selected.genome,
            replace(consolidated, reset_each_task=True),
        ),
        ConditionSpec(
            "SELECTED_FROZEN",
            selected.genome,
            replace(consolidated, genome_trainable=False),
        ),
        ConditionSpec(
            "ALTERNATE_CONSOLIDATED",
            alternate.genome,
            replace(alternate.training, mode=GeneticTrainingMode.CONSOLIDATED),
        ),
        ConditionSpec(
            "FAST_HEAD_CONSOLIDATED",
            GenomeSpec(GenomeKind.FAST_HEAD, output_scale=selected.genome.output_scale),
            consolidated,
        ),
        ConditionSpec(
            "NO_GENOME",
            GenomeSpec(GenomeKind.NONE, output_scale=0.0),
            replace(consolidated, mode=GeneticTrainingMode.JOINT),
        ),
        ConditionSpec(
            "CAPACITY_MATCHED_BODY",
            selected.genome,
            replace(consolidated, capacity_matched_body=True),
        ),
    )
    return {condition.name: condition for condition in conditions}


def run_canonical_campaign(
    *,
    selection_path: Path,
    controller_path: Path,
    reference_records: list[TrialRecord],
    output_root: Path,
    device: torch.device,
) -> dict[str, Any]:
    config = LifetimeConfig()
    registry = canonical_registry(selection_path)
    histories = tuple(HISTORIES[index % 3] for index in range(len(CANONICAL_SEEDS)))
    lifetime_count = 0
    for seed, history in zip(CANONICAL_SEEDS, histories, strict=True):
        for condition in registry.values():
            output = output_root / "lifetimes" / f"{seed}_{condition.name}.json"
            if not (output.exists() and output.with_suffix(".pt").exists()):
                run_lifetime(
                    condition=condition,
                    seed=seed,
                    history=history,
                    controller_path=controller_path,
                    reference_records=reference_records,
                    config=config,
                    device=device,
                    output_path=output,
                )
            lifetime_count += 1
    common_recoveries = (
        RecoveryCondition.INHERITED_ALL,
        RecoveryCondition.BODY_GENOME_RESET,
        RecoveryCondition.BODY_REINITIALIZED_GENOME,
        RecoveryCondition.REINITIALIZED_ALL,
    )
    recovery_count = 0
    for seed in CANONICAL_SEEDS:
        for condition in registry.values():
            checkpoint = output_root / "lifetimes" / f"{seed}_{condition.name}.pt"
            for recovery in common_recoveries:
                output = output_root / "recovery" / f"{seed}_{condition.name}_{recovery.value}.json"
                if not output.exists():
                    run_recovery(
                        checkpoint_path=checkpoint,
                        recovery_condition=recovery,
                        controller_path=controller_path,
                        reference_records=reference_records,
                        device=device,
                        output_path=output,
                    )
                recovery_count += 1
        selected_checkpoint = (
            output_root / "lifetimes" / f"{seed}_SELECTED_CONSOLIDATED.pt"
        )
        next_seed = CANONICAL_SEEDS[(CANONICAL_SEEDS.index(seed) + 1) % len(CANONICAL_SEEDS)]
        swapped_checkpoint = (
            output_root / "lifetimes" / f"{next_seed}_SELECTED_CONSOLIDATED.pt"
        )
        for recovery in (
            RecoveryCondition.ATTENTION_ONLY,
            RecoveryCondition.RESIDUAL_ONLY,
            RecoveryCondition.HEAD_ONLY,
            RecoveryCondition.SWAPPED_GENOME,
        ):
            output = output_root / "recovery" / f"{seed}_SELECTED_CONSOLIDATED_{recovery.value}.json"
            if not output.exists():
                run_recovery(
                    checkpoint_path=selected_checkpoint,
                    recovery_condition=recovery,
                    controller_path=controller_path,
                    reference_records=reference_records,
                    device=device,
                    output_path=output,
                    swapped_checkpoint_path=(
                        swapped_checkpoint
                        if recovery is RecoveryCondition.SWAPPED_GENOME
                        else None
                    ),
                )
            recovery_count += 1
    manifest = {
        "schema": "phase5.8-canonical-manifest-v1",
        "status": "CANONICAL_COMPLETE_NOT_YET_ANALYSED",
        "lifetimes": lifetime_count,
        "recovery_files": recovery_count,
        "recovery_curves": recovery_count * 4,
        "conditions": tuple(registry),
        "seeds": CANONICAL_SEEDS,
        "controller_updates": 0,
        "official_test_loaded": False,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest
