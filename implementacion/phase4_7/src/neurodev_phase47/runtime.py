"""Integración con la vida Phase 4.6 y señal funcional de redundancia."""

from __future__ import annotations

import math
from typing import Any, cast

import neurodev_phase46.runner as phase46_runner
import torch
from neurodev_phase2.models.dynamic_mlp import DynamicMLP, ResidualMLPBlock
from neurodev_phase4.evaluation.neural_data import NeuralTask
from neurodev_phase4.evaluation.scenario_bundle import Scenario
from neurodev_phase4.genome.representation import TypedGenome
from neurodev_phase46.controller import StructuralPolicy
from neurodev_phase46.data import TaskData
from neurodev_phase46.evaluation import run_policy_lifetime


def run_policy_lifetime47(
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
    original = phase46_runner._redundancy_proxy
    phase46_runner._redundancy_proxy = _functional_redundancy_proxy
    try:
        return run_policy_lifetime(
            genome=genome,
            data=data,
            config=config,
            device=device,
            scenario=scenario,
            family=family,
            input_features=input_features,
            classes=classes,
            initial_width=initial_width,
            policy=policy,
            intervention=intervention,
        )
    finally:
        phase46_runner._redundancy_proxy = original


def _functional_redundancy_proxy(
    model: DynamicMLP,
    tasks: tuple[NeuralTask, ...],
    births: list[int],
    step: int,
    maturity: int,
    device: torch.device,
    probe_size: int,
    maximum_damage: float,
) -> float:
    del maximum_damage
    candidates = [index for index, birth in enumerate(births) if step - birth >= maturity]
    if not candidates or not tasks:
        return 0.0
    was_training = model.training
    model.eval()
    probes = [task.evaluate_x[:probe_size].to(device) for task in tasks]
    with torch.inference_mode():
        baseline = [model(probe).detach() for probe in probes]
    best = 0.0
    for index in candidates:
        block = cast(ResidualMLPBlock, model.blocks[index])
        was_active = block.active
        block.set_active(False)
        with torch.inference_mode():
            ablated = [model(probe) for probe in probes]
        block.set_active(was_active)
        squared_delta = sum(
            float((left - right).square().mean().item())
            for left, right in zip(baseline, ablated, strict=True)
        ) / len(baseline)
        squared_scale = sum(
            float(left.square().mean().item()) for left in baseline
        ) / len(baseline)
        relative = math.sqrt(squared_delta / max(1e-12, squared_scale))
        best = max(best, math.exp(-20.0 * relative))
    model.train(was_training)
    return best

