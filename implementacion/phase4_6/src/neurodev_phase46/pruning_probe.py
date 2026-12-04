"""Sonda dirigida, congelada y separada de las vidas naturales."""

from __future__ import annotations

from typing import Any, cast

import torch
from neurodev_phase2.morphisms.compaction import parameter_count
from neurodev_phase4.evaluation.neural_lifetime import _move_optimizer
from neurodev_phase4.evaluation.task_families import TaskPartition
from neurodev_phase4.genome.birth import BirthSpec, birth_organism
from neurodev_phase4.genome.representation import TypedGenome

from neurodev_phase46.controller import (
    FEATURE_NAMES,
    ActionRidgeModel,
    LearnedUtilityPolicy,
    StructuralAction,
)
from neurodev_phase46.data import TaskData
from neurodev_phase46.evaluation import _inject_branch, make_scenario
from neurodev_phase46.runner import _execute_action, _redundancy_proxy


def run_probe(
    *,
    model: ActionRidgeModel,
    genome: TypedGenome,
    data: TaskData,
    config: dict[str, Any],
    device: torch.device,
    family: str,
    classes: int,
    input_features: int,
    seeds: list[int],
    widths: list[int],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    structure = cast(dict[str, Any], config["structure"])
    probe_size = int(config["training"]["probe_size"])
    minimum_age = int(structure["minimum_prune_age"])
    for seed in seeds:
        scenario = make_scenario(seed, family, TaskPartition.META)
        tasks = data.tasks(scenario.partition, scenario.task_order_seed)
        for width in widths:
            for branch_type in ("dormant", "active_control"):
                organism = birth_organism(
                    genome,
                    BirthSpec(
                        birth_id=f"p46-prune-{branch_type}-{seed}-w{width}",
                        birth_seed=scenario.streams.birth,
                        replay_seed=scenario.streams.replay,
                        input_features=input_features,
                        hidden_width=width,
                        classes=classes,
                    ),
                )
                _inject_branch(organism, branch_type, scenario.streams.mutation)
                candidate = organism.model.to(device)
                _move_optimizer(organism.optimizer, device)
                births = [-100_000]
                redundancy = _redundancy_proxy(
                    candidate,
                    tasks[:1],
                    births,
                    minimum_age,
                    minimum_age,
                    device,
                    probe_size,
                    float(structure["maximum_prune_damage"]),
                )
                context = _probe_context(
                    model,
                    redundancy=redundancy,
                    parameter_pressure=parameter_count(candidate)
                    / int(structure["hard_parameter_cap"]),
                )
                policy = LearnedUtilityPolicy(
                    model,
                    margin=float(config["controller"]["margin"]),
                    min_samples_per_action=1,
                    feature_clip_z=float(config["controller"]["feature_clip_z"]),
                )
                action = policy.select(
                    context, (StructuralAction.NOOP, StructuralAction.PRUNE)
                )
                _, _, _, outcome = _execute_action(
                    action,
                    candidate,
                    organism.optimizer,
                    tasks[0],
                    tasks[:1],
                    births,
                    minimum_age,
                    structure,
                    device,
                    probe_size,
                )
                rows.append(
                    {
                        "probe_key": f"{family}:{seed}:{width}:{branch_type}",
                        "family": family,
                        "seed": seed,
                        "width": width,
                        "branch_type": branch_type,
                        "parameters": parameter_count(candidate),
                        "redundancy": redundancy,
                        "context": dict(zip(FEATURE_NAMES, context, strict=True)),
                        "selected_action": action.value,
                        "accepted": outcome.committed
                        and action is StructuralAction.PRUNE,
                        "damage": outcome.damage,
                        "reason": outcome.reason,
                        "ood": policy.ood_count > 0,
                        "audit_reason": policy.last_audit_reason,
                    }
                )
                del organism, candidate
                if device.type == "cuda":
                    torch.cuda.empty_cache()
    return rows


def _probe_context(
    model: ActionRidgeModel,
    *,
    redundancy: float,
    parameter_pressure: float,
) -> tuple[float, ...]:
    values = list(model.feature_mean)
    values[FEATURE_NAMES.index("redundancy")] = redundancy
    values[FEATURE_NAMES.index("parameter_pressure")] = parameter_pressure
    return tuple(values)
