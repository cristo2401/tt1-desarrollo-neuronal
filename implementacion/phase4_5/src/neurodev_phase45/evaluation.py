"""Evaluación pareada de una vida con dimensiones de nacimiento explícitas."""

from __future__ import annotations

import copy
import random
import re
from dataclasses import asdict
from typing import Any, Protocol

import neurodev_phase4.evaluation.neural_lifetime as neural_lifetime
import torch
from neurodev_phase4.evaluation.fitness import LifetimeResult
from neurodev_phase4.evaluation.neural_lifetime import NeuralLifetimeRunner
from neurodev_phase4.evaluation.scenario_bundle import RNGStreams, Scenario
from neurodev_phase4.evaluation.task_families import TaskPartition
from neurodev_phase4.genome.birth import BirthSpec, birth_organism
from neurodev_phase4.genome.representation import TypedGenome


class LifetimeData(Protocol):
    @property
    def evidence(self) -> dict[str, str | bool]: ...


def make_scenario(seed: int, family: str) -> Scenario:
    randomizer = random.Random(f"p45:{family}:{seed}")
    streams = RNGStreams(*(randomizer.randrange(2**31) for _ in range(6)))
    return Scenario(
        scenario_id=f"p45-{family}-s{seed}",
        task_family_id=f"P45_{family.upper()}",
        partition=TaskPartition.EVO,
        replica_index=0,
        task_order_seed=randomizer.randrange(2**31),
        streams=streams,
    )


def run_lifetime(
    *,
    genome: TypedGenome,
    data: LifetimeData,
    base_config: dict[str, Any],
    device: torch.device,
    scenario: Scenario,
    family: str,
    input_features: int,
    classes: int,
    initial_width: int,
    allow_growth: bool,
) -> dict[str, Any]:
    config = copy.deepcopy(base_config)
    if not allow_growth:
        config["structure"]["maximum_actions_per_life"] = 0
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
    runner = NeuralLifetimeRunner(data, config, device)  # type: ignore[arg-type]
    result, transaction_rejections = _transactional_call(runner, organism, scenario)
    detail = next(iter(runner.details.values()))
    detail["transaction_rejections"] = transaction_rejections
    return {
        "genome_id": genome.genome_id,
        "genome_hash": genome.genome_hash,
        "scenario_id": scenario.scenario_id,
        "scenario_streams": asdict(scenario.streams),
        "task_order_seed": scenario.task_order_seed,
        "family": family,
        "input_features": input_features,
        "classes": classes,
        "initial_width": initial_width,
        "growth_allowed": allow_growth,
        "metrics": _metrics(result),
        "detail": detail,
    }


def _transactional_call(
    runner: NeuralLifetimeRunner,
    organism: Any,
    scenario: Scenario,
) -> tuple[LifetimeResult, list[dict[str, Any]]]:
    """Convierte una propuesta fuera de tolerancia en rollback, nunca en commit."""

    original_grow = neural_lifetime._grow
    rejections: list[dict[str, Any]] = []

    def safe_grow(*args: Any, **kwargs: Any) -> Any:
        try:
            return original_grow(*args, **kwargs)
        except RuntimeError as error:
            message = str(error)
            if not message.startswith("genetic growth changed function by "):
                raise
            match = re.search(r"by ([0-9.eE+-]+)$", message)
            step = int(args[4]) if len(args) > 4 else int(kwargs["step"])
            rejections.append(
                {
                    "step": step,
                    "reason": "FUNCTION_TOLERANCE_EXCEEDED",
                    "attempted_function_delta": (
                        float(match.group(1)) if match is not None else None
                    ),
                    "rollback": True,
                    "committed": False,
                }
            )
            return None

    neural_lifetime._grow = safe_grow
    try:
        return runner(organism, scenario), rejections
    finally:
        neural_lifetime._grow = original_grow


def nearest_static_width(input_features: int, classes: int, target: int) -> int:
    denominator = input_features + classes + 1
    estimate = max(1, round((target - classes) / denominator))
    candidates = range(max(1, estimate - 2), estimate + 3)
    return min(
        candidates,
        key=lambda width: abs(static_parameters(input_features, classes, width) - target),
    )


def static_parameters(input_features: int, classes: int, width: int) -> int:
    return input_features * width + width + width * classes + classes


def _metrics(result: LifetimeResult) -> dict[str, Any]:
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
