from __future__ import annotations

import torch
from neurodev_phase2.models.dynamic_mlp import DynamicMLP, ResidualMLPBlock
from neurodev_phase2.morphisms.add_residual import add_zero_residual_block
from neurodev_phase4.evaluation.neural_data import NeuralTask

from neurodev_phase47.runtime import _functional_redundancy_proxy


def test_functional_redundancy_distinguishes_dormant_and_active() -> None:
    base = DynamicMLP(8, 8, 3)
    model = add_zero_residual_block(base, "test").model
    task = NeuralTask(
        "task",
        (0, 2),
        torch.randn(16, 8),
        torch.randint(0, 3, (16,)),
        torch.randn(16, 8),
        torch.randint(0, 3, (16,)),
        "test",
    )
    dormant = _functional_redundancy_proxy(
        model, (task,), [-100], 0, 1, torch.device("cpu"), 16, 0.01
    )
    block = model.blocks[0]
    assert isinstance(block, ResidualMLPBlock)
    with torch.no_grad():
        block.output_projection.weight.normal_(0.0, 0.2)
    active = _functional_redundancy_proxy(
        model, (task,), [-100], 0, 1, torch.device("cpu"), 16, 0.01
    )
    assert dormant == 1.0
    assert active < dormant

