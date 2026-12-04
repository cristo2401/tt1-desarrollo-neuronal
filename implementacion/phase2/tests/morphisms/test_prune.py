from __future__ import annotations

import torch

from neurodev_phase2.models.dynamic_mlp import DynamicMLP
from neurodev_phase2.morphisms.compaction import parameter_count
from neurodev_phase2.morphisms.prune_linear import (
    compact_linear,
    logical_prune,
    prune_widen_duplicates,
)
from neurodev_phase2.morphisms.widen_linear import widen_linear


def test_prune_duplicate_roundtrip() -> None:
    torch.manual_seed(6)
    original = DynamicMLP(16, 8, 3).double()
    observations = torch.randn(9, 16, dtype=torch.float64)
    widened = widen_linear(original, 13, "widen")
    assert widened.widen_record is not None
    pruned = prune_widen_duplicates(widened.model, widened.widen_record, "prune")
    assert torch.allclose(original(observations), pruned.model(observations), atol=1e-8, rtol=0)


def test_prune_compacts_parameter_count_and_next_layer() -> None:
    model = DynamicMLP(16, 8, 3)
    compacted = compact_linear(model, (1, 6), "compact")
    assert parameter_count(compacted.model) < parameter_count(model)
    assert compacted.model.output.in_features == 6  # type: ignore[attr-defined]


def test_logical_prune_preserves_shape_but_masks_units() -> None:
    model = DynamicMLP(16, 8, 3)
    result = logical_prune(model, (2, 5), "mask")
    assert parameter_count(result.model) == parameter_count(model)
    assert result.model.hidden_mask[[2, 5]].sum().item() == 0  # type: ignore[attr-defined]
