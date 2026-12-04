"""Diagnóstico resumido; nunca persiste activaciones completas de batches."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, cast

import torch
from torch import Tensor, nn


@dataclass(slots=True)
class ExponentialMovingAverage:
    decay: float
    value: float = 0.0
    initialized: bool = False

    def __post_init__(self) -> None:
        if not 0 <= self.decay < 1:
            raise ValueError("EMA decay must be in [0, 1)")

    def update(self, observation: float) -> float:
        if not math.isfinite(observation):
            raise ValueError("EMA observations must be finite")
        if not self.initialized:
            self.value = observation
            self.initialized = True
        else:
            self.value = self.decay * self.value + (1 - self.decay) * observation
        return self.value


@dataclass(frozen=True, slots=True)
class ActivationStatistics:
    mean: float
    std: float
    norm: float
    sparsity: float
    saturation_ratio: float
    dead_unit_ratio: float
    usage: float


@dataclass(frozen=True, slots=True)
class GradientStatistics:
    norm: float
    variance: float
    gradient_to_weight_ratio: float
    update_norm: float
    non_finite_count: int
    available: bool


@dataclass(frozen=True, slots=True)
class ModuleCost:
    parameters_total: int
    parameters_active: int
    estimated_flops: int
    parameter_bytes: int


@dataclass(frozen=True, slots=True)
class ModuleDiagnostic:
    module_id: str
    age: int
    lifecycle_state: str
    activation: ActivationStatistics
    gradient: GradientStatistics
    redundancy: float
    interventional_importance: float
    cost: ModuleCost
    protected: bool
    diagnostic_windows: int


@dataclass(frozen=True, slots=True)
class GlobalDiagnostic:
    global_step: int
    task_id: str | None
    train_loss: float
    validation_loss: float
    loss_slope: float
    plateau: float
    overfit: float
    novelty: float
    interference: float
    forgetting: float
    saturation: float
    budget_pressure: float
    recent_actions: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class DiagnosticSnapshot:
    global_state: GlobalDiagnostic
    modules: tuple[ModuleDiagnostic, ...]
    schema_version: str = "1.0.0"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def module(self, module_id: str) -> ModuleDiagnostic:
        for item in self.modules:
            if item.module_id == module_id:
                return item
        raise KeyError(module_id)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> DiagnosticSnapshot:
        global_state = GlobalDiagnostic(**payload["global_state"])
        modules = tuple(
            ModuleDiagnostic(
                module_id=item["module_id"],
                age=int(item["age"]),
                lifecycle_state=item["lifecycle_state"],
                activation=ActivationStatistics(**item["activation"]),
                gradient=GradientStatistics(**item["gradient"]),
                redundancy=float(item["redundancy"]),
                interventional_importance=float(item["interventional_importance"]),
                cost=ModuleCost(**item["cost"]),
                protected=bool(item["protected"]),
                diagnostic_windows=int(item["diagnostic_windows"]),
            )
            for item in payload["modules"]
        )
        return cls(global_state, modules, payload.get("schema_version", "1.0.0"))


def summarize_activation(
    activation: Tensor,
    *,
    epsilon: float = 1e-8,
    saturation_threshold: float = 10.0,
) -> ActivationStatistics:
    values = activation.detach()
    if not torch.isfinite(values).all():
        raise ValueError("activation contains NaN or Inf")
    flattened = values.reshape(values.shape[0], -1)
    per_example = flattened.abs().amax(dim=1)
    per_unit = flattened.abs().amax(dim=0)
    return ActivationStatistics(
        mean=float(values.mean().item()),
        std=float(values.std(unbiased=False).item()),
        norm=float(values.norm().item()),
        sparsity=float((values.abs() <= epsilon).float().mean().item()),
        saturation_ratio=float((values.abs() >= saturation_threshold).float().mean().item()),
        dead_unit_ratio=float((per_unit <= epsilon).float().mean().item()),
        usage=float((per_example > epsilon).float().mean().item()),
    )


def summarize_gradients(
    gradients: tuple[Tensor, ...],
    weights: tuple[Tensor, ...],
    *,
    update_norm: float = 0.0,
) -> GradientStatistics:
    if not gradients:
        return GradientStatistics(0.0, 0.0, 0.0, update_norm, 0, False)
    flat_grad = torch.cat([gradient.detach().reshape(-1).float() for gradient in gradients])
    flat_weight = torch.cat([weight.detach().reshape(-1).float() for weight in weights])
    non_finite = int((~torch.isfinite(flat_grad)).sum().item())
    finite_grad = torch.nan_to_num(flat_grad)
    return GradientStatistics(
        norm=float(finite_grad.norm().item()),
        variance=float(finite_grad.var(unbiased=False).item()),
        gradient_to_weight_ratio=float(
            finite_grad.norm().item() / (flat_weight.norm().item() + 1e-12)
        ),
        update_norm=update_norm,
        non_finite_count=non_finite,
        available=True,
    )


def cosine_redundancy(first: Tensor, second: Tensor) -> float:
    first_flat = first.detach().reshape(-1).float()
    second_flat = second.detach().reshape(-1).float()
    if first_flat.shape != second_flat.shape:
        raise ValueError("redundancy probes must have identical shapes")
    return float(torch.nn.functional.cosine_similarity(first_flat, second_flat, dim=0).item())


class ActivationProbe:
    """Capture one summarized output per requested module during an inference-only forward."""

    def observe(
        self,
        model: nn.Module,
        observations: Tensor,
        module_paths: tuple[str, ...],
    ) -> tuple[Tensor, dict[str, ActivationStatistics]]:
        modules = dict(model.named_modules())
        missing = set(module_paths) - set(modules)
        if missing:
            raise KeyError(f"unknown module paths: {sorted(missing)}")
        summaries: dict[str, ActivationStatistics] = {}
        handles: list[torch.utils.hooks.RemovableHandle] = []

        def make_hook(name: str) -> Any:
            def hook(_module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> None:
                summaries[name] = summarize_activation(cast(Tensor, output))

            return hook

        for path in module_paths:
            handles.append(modules[path].register_forward_hook(make_hook(path)))
        training = model.training
        try:
            model.eval()
            with torch.inference_mode():
                output = cast(Tensor, model(observations))
        finally:
            model.train(training)
            for handle in handles:
                handle.remove()
        return output, summaries
