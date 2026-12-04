"""Shadow funcional read-only más dry optimizer step aislado sobre una copia conjunta."""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass(frozen=True, slots=True)
class ShadowThresholds:
    max_abs_logit_delta: float = 1e-8
    max_relative_logit_delta: float = 1e-8
    min_prediction_agreement: float = 1.0
    max_loss_shock: float = 1e-8


@dataclass(frozen=True, slots=True)
class ShadowValidationReport:
    passed: bool
    outputs_finite: bool
    loss_finite: bool
    max_abs_logit_delta: float
    relative_logit_delta: float
    prediction_agreement: float
    loss_before: float | None
    loss_after: float | None
    loss_shock: float | None
    optimization_dry_step: str = "SKIPPED_NOT_REQUESTED"
    gradients_finite: bool | None = None
    optimizer_state_valid: bool | None = None
    parameters_updated: bool | None = None
    failure_reason: str | None = None


def validate_shadow(
    active: nn.Module,
    candidate: nn.Module,
    observations: Tensor,
    thresholds: ShadowThresholds,
    targets: Tensor | None = None,
    candidate_optimizer: torch.optim.AdamW | None = None,
    run_optimization_dry_step: bool = False,
) -> ShadowValidationReport:
    active_training = active.training
    candidate_training = candidate.training
    active.eval()
    candidate.eval()
    with torch.inference_mode():
        before = active(observations)
        after = candidate(observations)
    active.train(active_training)
    candidate.train(candidate_training)
    outputs_finite = bool(torch.isfinite(before).all() and torch.isfinite(after).all())
    delta = (before - after).abs()
    max_abs = float(delta.max().item())
    denominator = float(before.norm().item()) + torch.finfo(before.dtype).eps
    relative = float(delta.norm().item()) / denominator
    agreement = float((before.argmax(1) == after.argmax(1)).float().mean().item())
    loss_before: float | None = None
    loss_after: float | None = None
    loss_shock: float | None = None
    loss_finite = True
    if targets is not None:
        loss_function = nn.CrossEntropyLoss()
        loss_before = float(loss_function(before, targets).item())
        loss_after = float(loss_function(after, targets).item())
        loss_shock = loss_after - loss_before
        loss_finite = math.isfinite(loss_before) and math.isfinite(loss_after)
    dry_status = "SKIPPED_NOT_REQUESTED"
    gradients_finite: bool | None = None
    optimizer_state_valid: bool | None = None
    parameters_updated: bool | None = None
    if run_optimization_dry_step:
        if targets is None or candidate_optimizer is None:
            raise ValueError("optimization dry step requires targets and candidate optimizer")
        (
            dry_status,
            gradients_finite,
            optimizer_state_valid,
            parameters_updated,
        ) = _optimization_dry_step(candidate, candidate_optimizer, observations, targets)

    passed = (
        outputs_finite
        and loss_finite
        and max_abs <= thresholds.max_abs_logit_delta
        and relative <= thresholds.max_relative_logit_delta
        and agreement >= thresholds.min_prediction_agreement
        and (loss_shock is None or loss_shock <= thresholds.max_loss_shock)
        and dry_status in {"PASSED", "SKIPPED_NOT_REQUESTED"}
    )
    reason: str | None = None
    if not outputs_finite:
        reason = "NON_FINITE_OUTPUT"
    elif not loss_finite:
        reason = "LOSS_SHOCK"
    elif dry_status == "NON_FINITE_GRADIENT":
        reason = dry_status
    elif dry_status != "PASSED" and run_optimization_dry_step:
        reason = "OPTIMIZER_STATE_CORRUPTION"
    elif not passed:
        reason = "FUNCTIONAL_DISCONTINUITY"
    return ShadowValidationReport(
        passed,
        outputs_finite,
        loss_finite,
        max_abs,
        relative,
        agreement,
        loss_before,
        loss_after,
        loss_shock,
        optimization_dry_step=dry_status,
        gradients_finite=gradients_finite,
        optimizer_state_valid=optimizer_state_valid,
        parameters_updated=parameters_updated,
        failure_reason=reason,
    )


def _optimization_dry_step(
    candidate: nn.Module,
    optimizer: torch.optim.AdamW,
    observations: Tensor,
    targets: Tensor,
) -> tuple[str, bool, bool, bool]:
    """Update a joint deepcopy so the candidate, optimizer and RNG remain untouched."""
    cpu_rng = torch.get_rng_state().clone()
    cuda_rng = (
        tuple(state.clone() for state in torch.cuda.get_rng_state_all())
        if torch.cuda.is_available()
        else ()
    )
    dry_model, dry_optimizer = deepcopy((candidate, optimizer))
    try:
        dry_model.train()
        before = {
            name: parameter.detach().clone() for name, parameter in dry_model.named_parameters()
        }
        dry_optimizer.zero_grad(set_to_none=True)
        loss = nn.CrossEntropyLoss()(dry_model(observations), targets)
        loss.backward()
        gradients = [
            parameter.grad for parameter in dry_model.parameters() if parameter.requires_grad
        ]
        gradients_finite = all(
            gradient is not None and bool(torch.isfinite(gradient).all()) for gradient in gradients
        )
        if not gradients_finite:
            return "NON_FINITE_GRADIENT", False, False, False
        dry_optimizer.step()
        parameters_updated = any(
            not torch.equal(before[name], parameter.detach())
            for name, parameter in dry_model.named_parameters()
        )
        active = {id(parameter) for parameter in dry_model.parameters()}
        grouped = {
            id(parameter) for group in dry_optimizer.param_groups for parameter in group["params"]
        }
        states_valid = all(
            id(parameter) in active
            and all(
                not isinstance(value, Tensor) or bool(torch.isfinite(value).all())
                for value in state.values()
            )
            for parameter, state in dry_optimizer.state.items()
        )
        optimizer_state_valid = active == grouped and states_valid
        status = (
            "PASSED"
            if parameters_updated and optimizer_state_valid
            else "OPTIMIZER_STATE_CORRUPTION"
        )
        return status, True, optimizer_state_valid, parameters_updated
    finally:
        torch.set_rng_state(cpu_rng)
        if cuda_rng and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(list(cuda_rng))
