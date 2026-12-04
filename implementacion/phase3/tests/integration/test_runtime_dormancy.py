from __future__ import annotations

import torch
from neurodev_phase2.models.dynamic_mlp import DynamicMLP, ResidualMLPBlock


def test_residual_runtime_dormancy_and_reactivation_are_exact() -> None:
    torch.manual_seed(84)
    model = DynamicMLP(3, 5, 2).double()
    block = ResidualMLPBlock(5).double()
    with torch.no_grad():
        block.output_projection.weight.normal_()
        block.output_projection.bias.normal_()
    model.blocks.append(block)
    observations = torch.randn(9, 3, dtype=torch.float64)
    active = model(observations).detach().clone()
    block.set_active(False)
    dormant = model(observations).detach().clone()
    block.set_active(True)
    reactivated = model(observations).detach().clone()
    assert not torch.equal(active, dormant)
    assert torch.equal(active, reactivated)
