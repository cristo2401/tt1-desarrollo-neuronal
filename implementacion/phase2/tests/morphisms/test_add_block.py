from __future__ import annotations

import torch

from neurodev_phase2.models.dynamic_mlp import DynamicMLP
from neurodev_phase2.morphisms.add_residual import add_zero_residual_block


def test_add_zero_residual_preserves_output() -> None:
    torch.manual_seed(5)
    model = DynamicMLP(16, 8, 3).double()
    observations = torch.randn(7, 16, dtype=torch.float64)
    result = add_zero_residual_block(model, "add-1")
    assert torch.equal(model(observations), result.model(observations))
    assert len(result.model.blocks) == 1  # type: ignore[attr-defined]


def test_add_block_does_not_modify_active_model() -> None:
    model = DynamicMLP(16, 8, 3)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    add_zero_residual_block(model, "add-2")
    assert all(torch.equal(before[name], value) for name, value in model.state_dict().items())
