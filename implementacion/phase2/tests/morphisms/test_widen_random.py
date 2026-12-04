from __future__ import annotations

import torch

from neurodev_phase2.models.dynamic_mlp import DynamicMLP
from neurodev_phase2.morphisms.widen_linear import widen_linear


def test_random_widen_control_is_not_function_preserving() -> None:
    torch.manual_seed(31)
    model = DynamicMLP(16, 8, 3)
    observations = torch.randn(12, 16)
    result = widen_linear(model, 12, "random-control", random_new_units=True)
    assert not torch.allclose(model(observations), result.model(observations))
    assert result.mapping.mapping_hash
