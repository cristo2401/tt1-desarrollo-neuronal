from __future__ import annotations

from copy import deepcopy

import torch
from torch import Tensor, nn

from neurodev_phase2.development.validation import ShadowThresholds, validate_shadow
from neurodev_phase2.models.dynamic_mlp import DynamicMLP


def test_shadow_rejects_nan() -> None:
    class NaNModel(nn.Module):
        def forward(self, inputs: Tensor) -> Tensor:
            return torch.full((inputs.shape[0], 3), torch.nan, dtype=inputs.dtype)

    active = DynamicMLP(16, 8, 3).double()
    report = validate_shadow(active, NaNModel(), torch.randn(4, 16).double(), ShadowThresholds())
    assert not report.passed
    assert report.failure_reason == "NON_FINITE_OUTPUT"


def test_shadow_rejects_large_loss_shock() -> None:
    active = DynamicMLP(16, 8, 3).double()
    candidate = deepcopy(active)
    with torch.no_grad():
        candidate.output.bias.add_(10)
        candidate.output.bias[0].add_(10)
    observations = torch.randn(5, 16).double()
    targets = torch.ones(5, dtype=torch.long)
    report = validate_shadow(active, candidate, observations, ShadowThresholds(), targets)
    assert not report.passed
    assert report.optimization_dry_step == "SKIPPED_NOT_REQUESTED"


def test_shadow_validation_is_read_only() -> None:
    active = DynamicMLP(16, 8, 3).double()
    candidate = deepcopy(active)
    before = {name: tensor.clone() for name, tensor in active.state_dict().items()}
    validate_shadow(active, candidate, torch.randn(5, 16).double(), ShadowThresholds())
    assert all(torch.equal(before[name], value) for name, value in active.state_dict().items())


@torch.no_grad()
def _clone_state(model: nn.Module) -> dict[str, Tensor]:
    return {name: tensor.clone() for name, tensor in model.state_dict().items()}


def test_shadow_optimizer_dry_step_updates_only_a_copy() -> None:
    active = DynamicMLP(16, 8, 3)
    candidate = deepcopy(active)
    optimizer = torch.optim.AdamW(candidate.parameters(), lr=3e-4)
    observations = torch.randn(8, 16)
    targets = torch.arange(8) % 3
    before = _clone_state(candidate)
    report = validate_shadow(
        active,
        candidate,
        observations,
        ShadowThresholds(max_relative_logit_delta=1e-6),
        targets,
        optimizer,
        run_optimization_dry_step=True,
    )
    assert report.passed
    assert report.optimization_dry_step == "PASSED"
    assert report.gradients_finite
    assert report.optimizer_state_valid
    assert report.parameters_updated
    assert all(torch.equal(before[name], value) for name, value in candidate.state_dict().items())
