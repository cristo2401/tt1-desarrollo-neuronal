"""Construcción pareada de escenarios y ejecución de vidas Phase 4.6."""

from __future__ import annotations

import copy
import random
from dataclasses import asdict
from typing import Any, cast

import torch
from neurodev_phase2.development.actions import OptimizerPolicy
from neurodev_phase2.models.dynamic_mlp import DynamicMLP, ResidualMLPBlock
from neurodev_phase2.morphisms.add_residual import add_zero_residual_block
from neurodev_phase2.morphisms.optimizer_transfer import transfer_adamw
from neurodev_phase4.evaluation.fitness import LifetimeResult
from neurodev_phase4.evaluation.scenario_bundle import RNGStreams, Scenario
from neurodev_phase4.evaluation.task_families import TaskPartition
from neurodev_phase4.genome.birth import BirthSpec, OrganismInstance, birth_organism
from neurodev_phase4.genome.representation import TypedGenome
from neurodev_phase45.evaluation import run_lifetime

from neurodev_phase46.controller import StructuralPolicy
from neurodev_phase46.data import TaskData
from neurodev_phase46.runner import PolicyLifetimeRunner


def make_scenario(
    seed: int,
    family: str,
    partition: TaskPartition,
) -> Scenario:
    """Deriva todos los streams de un identificador estable y auditable."""

    randomizer = random.Random(f"p46:{family}:{partition.value}:{seed}")
    streams = RNGStreams(*(randomizer.randrange(2**31) for _ in range(6)))
    return Scenario(
        scenario_id=f"p46-{family}-{partition.value.lower()}-s{seed}",
        task_family_id=f"P46_{family.upper()}",
        partition=partition,
        replica_index=0,
        task_order_seed=randomizer.randrange(2**31),
        streams=streams,
    )


def resolved_lifetime_config(
    phase4_config: dict[str, Any], phase46_config: dict[str, Any]
) -> dict[str, Any]:
    """Compone entrenamiento heredado con el contrato congelado de Phase 4.6."""

    result = copy.deepcopy(phase4_config)
    result["training"].update(copy.deepcopy(phase46_config["training"]))
    result["structure"].update(copy.deepcopy(phase46_config["structure"]))
    result["fitness_budget"] = copy.deepcopy(phase46_config["fitness_budget"])
    result["reward"] = copy.deepcopy(phase46_config["reward"])
    return result


def run_policy_lifetime(
    *,
    genome: TypedGenome,
    data: TaskData,
    config: dict[str, Any],
    device: torch.device,
    scenario: Scenario,
    family: str,
    input_features: int,
    classes: int,
    initial_width: int,
    policy: StructuralPolicy,
    intervention: str = "ordinary",
) -> dict[str, Any]:
    organism = birth_organism(
        genome,
        BirthSpec(
            birth_id=f"{genome.genome_id}-{scenario.scenario_id}-w{initial_width}",
            birth_seed=scenario.streams.birth,
            replay_seed=scenario.streams.replay,
            input_features=input_features,
            hidden_width=initial_width,
            classes=classes,
        ),
    )
    birth_steps: tuple[int, ...] = ()
    if intervention != "ordinary":
        _inject_branch(organism, intervention, scenario.streams.mutation)
        birth_steps = (-100_000,)
    runner = PolicyLifetimeRunner(
        data,
        config,
        device,
        policy,
        family=family,
        classes=classes,
        initial_block_birth_steps=birth_steps,
    )
    result = runner(organism, scenario)
    detail = next(iter(runner.details.values()))
    return {
        "genome_id": genome.genome_id,
        "genome_hash": genome.genome_hash,
        "scenario_id": scenario.scenario_id,
        "scenario_streams": asdict(scenario.streams),
        "task_order_seed": scenario.task_order_seed,
        "partition": scenario.partition.value,
        "family": family,
        "input_features": input_features,
        "classes": classes,
        "initial_width": initial_width,
        "intervention": intervention,
        "metrics": result_metrics(result),
        "detail": detail,
    }


def run_heuristic_lifetime(
    *,
    genome: TypedGenome,
    data: TaskData,
    config: dict[str, Any],
    device: torch.device,
    scenario: Scenario,
    family: str,
    input_features: int,
    classes: int,
    initial_width: int,
    allow_growth: bool,
) -> dict[str, Any]:
    return run_lifetime(
        genome=genome,
        data=data,
        base_config=config,
        device=device,
        scenario=scenario,
        family=family,
        input_features=input_features,
        classes=classes,
        initial_width=initial_width,
        allow_growth=allow_growth,
    )


def result_metrics(result: LifetimeResult) -> dict[str, Any]:
    cost = result.cost.normalized
    penalty = result.stability.penalty
    scalar = (
        0.30 * result.performance
        + 0.25 * result.adaptation
        + 0.20 * result.retention
        - 0.15 * cost
        - 0.10 * penalty
    )
    return {
        "performance": result.performance,
        "adaptation": result.adaptation,
        "retention": result.retention,
        "cost_normalized": cost,
        "instability_penalty": penalty,
        "scalar_control": scalar,
        "feasible": result.stability.feasible,
        "cost": asdict(result.cost),
        "stability": asdict(result.stability),
        "phenotype": asdict(result.phenotype),
    }


def _inject_branch(
    organism: OrganismInstance,
    intervention: str,
    seed: int,
) -> None:
    if intervention not in {"dormant", "active_control"}:
        raise ValueError(f"unknown branch intervention {intervention!r}")
    model = organism.model
    morphism = add_zero_residual_block(model, f"p46-injected-{intervention}-{seed}")
    candidate = cast(DynamicMLP, morphism.model)
    optimizer = transfer_adamw(
        organism.optimizer,
        model,
        candidate,
        morphism.mapping,
        OptimizerPolicy.ZERO_NEW_MOMENTS,
        current_step=0,
    )
    if intervention == "active_control":
        block = cast(ResidualMLPBlock, candidate.blocks[-1])
        generator = torch.Generator(device=block.output_projection.weight.device)
        generator.manual_seed(seed)
        with torch.no_grad():
            block.output_projection.weight.normal_(0.0, 0.08, generator=generator)
            block.output_projection.bias.normal_(0.0, 0.02, generator=generator)
    else:
        cast(ResidualMLPBlock, candidate.blocks[-1]).set_active(False)
    organism.model = candidate
    organism.optimizer = optimizer
