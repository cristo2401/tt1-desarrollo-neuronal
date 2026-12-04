from __future__ import annotations

import torch

from neurodev_phase5.experiments.cifar_continual import (
    CIFARModularOrganism,
    _backward_transfer,
    _forgetting,
)
from neurodev_phase5.modules.primitives import ModuleKind


def test_cifar_model_uses_shared_head_and_conditional_branch() -> None:
    model = CIFARModularOrganism(
        10,
        16,
        (ModuleKind.MLP, ModuleKind.CONV1D, ModuleKind.ATTENTION_LITE),
        route_temperature=1.0,
    )
    logits, decision = model(torch.randn(4, 3, 32, 32), mode="hard")
    assert logits.shape == (4, 10)
    assert len(decision.selected_indices) == 1
    assert decision.active_parameters < decision.total_parameters


def test_cifar_continual_metrics_keep_sign() -> None:
    matrix = [[0.8, 0.5], [0.7, 0.9]]
    assert abs(_forgetting(matrix) - 0.1) < 1e-8
    assert abs(_backward_transfer(matrix) + 0.1) < 1e-8
