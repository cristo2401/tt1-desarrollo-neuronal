from __future__ import annotations

import torch

from neurodev_phase2.development.actions import DuplicateSelection
from neurodev_phase2.models.dynamic_mlp import DynamicMLP
from neurodev_phase2.morphisms.widen_linear import widen_linear


def test_widen_linear_preserves_output_fp64() -> None:
    torch.manual_seed(2)
    model = DynamicMLP(16, 8, 3).double()
    observations = torch.randn(11, 16, dtype=torch.float64)
    result = widen_linear(model, 13, "m1", DuplicateSelection.SEEDED_RANDOM, seed=91)
    delta = (model(observations) - result.model(observations)).abs().max().item()
    assert delta <= 1e-8
    assert result.widen_record is not None
    assert result.mapping.mapping_hash


def test_widen_linear_preserves_output_fp32() -> None:
    torch.manual_seed(3)
    model = DynamicMLP(16, 8, 3)
    observations = torch.randn(11, 16)
    result = widen_linear(model, 13, "m2", DuplicateSelection.FIRST_K)
    assert torch.allclose(model(observations), result.model(observations), atol=1e-5, rtol=0)


def test_seeded_selection_is_reproducible() -> None:
    model = DynamicMLP(16, 8, 3)
    first = widen_linear(model, 15, "m3", DuplicateSelection.SEEDED_RANDOM, seed=22)
    second = widen_linear(model, 15, "m4", DuplicateSelection.SEEDED_RANDOM, seed=22)
    assert first.widen_record is not None and second.widen_record is not None
    assert first.widen_record.index_map == second.widen_record.index_map
