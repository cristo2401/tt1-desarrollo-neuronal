"""Prueba dirigida: rama residual exactamente dormida y suficientemente madura."""

from __future__ import annotations

from typing import Any, cast

import torch
from neurodev_phase2.development.actions import OptimizerPolicy
from neurodev_phase2.models.dynamic_mlp import DynamicMLP
from neurodev_phase2.morphisms.add_residual import add_zero_residual_block
from neurodev_phase2.morphisms.compaction import parameter_count
from neurodev_phase2.morphisms.optimizer_transfer import transfer_adamw
from neurodev_phase4.evaluation.neural_data import FashionEvolutionData
from neurodev_phase4.evaluation.neural_lifetime import _prune_blocks
from neurodev_phase4.evaluation.task_families import TaskPartition
from neurodev_phase4.genome.decoder import decode_genome
from neurodev_phase4.genome.representation import TypedGenome


def run_dormant_probe(
    *,
    genome: TypedGenome,
    data: FashionEvolutionData,
    width: int,
    birth_age: int,
    tolerance: float,
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    model = DynamicMLP(784, width, 10).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)
    tasks = data.tasks(TaskPartition.EVO, seed)[:2]
    probe = tasks[0].evaluate_x[:128].to(device)
    with torch.inference_mode():
        before = model(probe).detach().clone()
    morphism = add_zero_residual_block(model, f"p45-dormant-w{width}-s{seed}")
    candidate = cast(DynamicMLP, morphism.model)
    optimizer = transfer_adamw(
        optimizer,
        model,
        candidate,
        morphism.mapping,
        OptimizerPolicy.ZERO_NEW_MOMENTS,
        current_step=0,
    )
    model = candidate
    with torch.inference_mode():
        after = model(probe)
    insertion_delta = float((before - after).abs().max().item())
    if insertion_delta > tolerance:
        raise RuntimeError(f"dormant probe insertion changed function by {insertion_delta}")
    parameters_with_branch = parameter_count(model)
    model, _, events, _, rejected = _prune_blocks(
        model,
        optimizer,
        decode_genome(genome),
        tasks,
        [-birth_age],
        0,
        1.0,
        0.01,
        device,
    )
    event = events[0]
    return {
        "source_seed": seed,
        "genome_id": genome.genome_id,
        "genome_hash": genome.genome_hash,
        "width": width,
        "parameters_with_branch": parameters_with_branch,
        "parameter_pressure": parameters_with_branch / 1_500_000,
        "insertion_function_delta": insertion_delta,
        "prune_event": event,
        "accepted": bool(event["accepted"]),
        "parameters_after": parameter_count(model),
        "rejected_as_destructive": rejected,
    }
