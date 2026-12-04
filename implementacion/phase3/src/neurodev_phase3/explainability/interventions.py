"""Ablación temporal con restauración de pesos, optimizer y RNG."""

from __future__ import annotations

import hashlib
import io
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, cast

import torch
from neurodev_phase2.development.rollback import capture_rng, restore_rng
from torch import Tensor, nn

from neurodev_phase3.explainability.probe_set import ProbeSet


@dataclass(frozen=True, slots=True)
class InterventionPlan:
    intervention_id: str
    module_id: str
    runtime_path: str
    mode: str = "BYPASS_RESIDUAL"
    cohort_indices: tuple[int, ...] = ()
    module_parameters: int = 0
    module_flops: int = 0
    parameter_cap: int = 1_500_000
    flops_cap: int = 1


@dataclass(frozen=True, slots=True)
class InterventionReport:
    intervention_id: str
    module_id: str
    probe_hash: str
    quality_active: float
    quality_ablated: float
    importance: float
    utility_per_cost: float
    model_restored: bool
    optimizer_restored: bool
    rng_restored: bool


QualityMetric = Callable[[Tensor, Tensor], float]


def negative_cross_entropy(logits: Tensor, targets: Tensor) -> float:
    return -float(nn.functional.cross_entropy(logits, targets).item())


class InterventionRunner:
    def run(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        probe: ProbeSet,
        plan: InterventionPlan,
        metric: QualityMetric = negative_cross_entropy,
    ) -> InterventionReport:
        model_hash_before = _state_hash(model.state_dict())
        optimizer_hash_before = _state_hash(optimizer.state_dict())
        rng_before = capture_rng()
        training = model.training
        model.eval()
        try:
            with torch.inference_mode():
                active_logits = cast(Tensor, model(probe.observations))
                quality_active = metric(active_logits, probe.targets)
                with temporary_ablation(model, plan):
                    ablated_logits = cast(Tensor, model(probe.observations))
                    quality_ablated = metric(ablated_logits, probe.targets)
        finally:
            model.train(training)
            restore_rng(rng_before)
        model_restored = _state_hash(model.state_dict()) == model_hash_before
        optimizer_restored = _state_hash(optimizer.state_dict()) == optimizer_hash_before
        rng_after = capture_rng()
        rng_restored = torch.equal(rng_before.torch_cpu_state, rng_after.torch_cpu_state)
        if not model_restored or not optimizer_restored or not rng_restored:
            raise RuntimeError("intervention failed to restore active state exactly")
        importance = quality_active - quality_ablated
        normalized_cost = plan.module_parameters / max(
            1, plan.parameter_cap
        ) + plan.module_flops / max(1, plan.flops_cap)
        utility = importance / (1e-12 + normalized_cost)
        return InterventionReport(
            plan.intervention_id,
            plan.module_id,
            probe.probe_hash,
            quality_active,
            quality_ablated,
            importance,
            utility,
            model_restored,
            optimizer_restored,
            rng_restored,
        )


@contextmanager
def temporary_ablation(model: nn.Module, plan: InterventionPlan) -> Iterator[None]:
    modules = dict(model.named_modules())
    if plan.mode == "MASK_COHORT":
        mask = getattr(model, "hidden_mask", None)
        if not isinstance(mask, Tensor):
            raise TypeError("MASK_COHORT requires a hidden_mask tensor")
        previous = mask.clone()
        try:
            mask[list(plan.cohort_indices)] = 0
            yield
        finally:
            mask.copy_(previous)
        return
    if plan.runtime_path not in modules:
        raise KeyError(f"unknown intervention path {plan.runtime_path!r}")
    module = modules[plan.runtime_path]

    def hook(_module: nn.Module, inputs: tuple[Any, ...], output: Any) -> Any:
        if plan.mode == "BYPASS_RESIDUAL":
            return inputs[0]
        if plan.mode == "ZERO_OUTPUT":
            return torch.zeros_like(cast(Tensor, output))
        raise ValueError(f"unknown intervention mode {plan.mode!r}")

    handle = module.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def _state_hash(state: dict[str, Any]) -> str:
    buffer = io.BytesIO()
    torch.save(state, buffer)
    return hashlib.sha256(buffer.getvalue()).hexdigest()
