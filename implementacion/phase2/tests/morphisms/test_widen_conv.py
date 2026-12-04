from __future__ import annotations

import torch

from neurodev_phase2.models.small_cnn import SmallCNN
from neurodev_phase2.morphisms.prune_conv import prune_widen_duplicates
from neurodev_phase2.morphisms.widen_conv import widen_conv


def test_widen_conv_preserves_output() -> None:
    torch.manual_seed(4)
    model = SmallCNN(4, 7, 3).double()
    observations = torch.randn(5, 1, 12, 12, dtype=torch.float64)
    result = widen_conv(model, 7, "conv-widen")
    assert torch.allclose(model(observations), result.model(observations), atol=1e-8, rtol=0)


def test_generality_cnn_contains_no_batchnorm() -> None:
    model = SmallCNN()
    assert not any("BatchNorm" in type(module).__name__ for module in model.modules())


def test_widen_prune_conv_roundtrip_preserves_output() -> None:
    torch.manual_seed(14)
    original = SmallCNN(4, 7, 3).double()
    observations = torch.randn(5, 1, 12, 12, dtype=torch.float64)
    widened = widen_conv(original, 7, "conv-grow")
    assert widened.widen_record is not None
    pruned = prune_widen_duplicates(widened.model, widened.widen_record, "conv-prune")
    assert torch.allclose(original(observations), pruned.model(observations), atol=1e-8, rtol=0)
    assert pruned.model.conv1.out_channels == 4  # type: ignore[attr-defined]
