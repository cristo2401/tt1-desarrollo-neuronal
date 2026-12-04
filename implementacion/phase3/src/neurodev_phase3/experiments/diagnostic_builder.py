"""Diagnósticos online calibrados a partir del organismo y probes de validación."""

from __future__ import annotations

import math
from dataclasses import replace

import torch
from neurodev_phase2.models.dynamic_mlp import DynamicMLP
from neurodev_phase2.morphisms.compaction import parameter_count
from torch import Tensor, nn

from neurodev_phase3.organism.diagnostics import (
    ActivationStatistics,
    DiagnosticSnapshot,
    GlobalDiagnostic,
    GradientStatistics,
    ModuleCost,
    ModuleDiagnostic,
    summarize_activation,
)
from neurodev_phase3.organism.lifecycle import LifecycleRegistry, ModuleLifecycleState


def build_diagnostic_snapshot(
    model: DynamicMLP,
    registry: LifecycleRegistry,
    observations: Tensor,
    targets: Tensor,
    *,
    global_step: int,
    task_id: str,
    train_loss: float,
    validation_loss: float,
    loss_history: tuple[float, ...],
    novelty: float,
    interference: float,
    forgetting: float,
    hard_parameter_cap: int,
    recent_actions: tuple[str, ...],
    gradient_ratios: dict[str, float],
) -> DiagnosticSnapshot:
    training = model.training
    model.eval()
    with torch.inference_mode():
        representations, baseline_loss = _representations_and_loss(model, observations, targets)
        modules: list[ModuleDiagnostic] = []
        for module_id, vital in sorted(registry.modules.items()):
            if vital.lifecycle_state == ModuleLifecycleState.DEAD.value:
                continue
            values = _module_values(vital.runtime_path, vital.cohort_indices, representations)
            activation = _capacity_activation(values)
            if vital.runtime_path not in {None, "hidden"}:
                relative_contribution = float(
                    (values.norm() / (representations["hidden"].norm() + 1e-8)).item()
                )
                activation = replace(
                    activation,
                    usage=_clip(relative_contribution),
                    saturation_ratio=_clip(relative_contribution),
                )
            importance = _interventional_importance(
                model,
                vital.runtime_path,
                vital.cohort_indices,
                vital.lifecycle_state,
                observations,
                targets,
                baseline_loss,
            )
            cost = _module_cost(model, vital.runtime_path, vital.cohort_indices)
            modules.append(
                ModuleDiagnostic(
                    module_id=module_id,
                    age=max(0, global_step - vital.birth_step),
                    lifecycle_state=vital.lifecycle_state,
                    activation=activation,
                    gradient=GradientStatistics(
                        norm=gradient_ratios.get(module_id, 0.0),
                        variance=0.0,
                        gradient_to_weight_ratio=gradient_ratios.get(module_id, 0.0),
                        update_norm=0.0,
                        non_finite_count=0,
                        available=module_id in gradient_ratios,
                    ),
                    redundancy=_redundancy(values),
                    interventional_importance=importance,
                    cost=cost,
                    protected=vital.protected,
                    diagnostic_windows=vital.diagnostic_windows + 1,
                )
            )
    model.train(training)
    plateau, slope = _plateau_and_slope(loss_history, validation_loss)
    relative_gap = (validation_loss - train_loss) / max(validation_loss, 1e-8)
    # Una brecha pequeña es ruido normal de minibatch; sólo penaliza crecimiento
    # después de 10%, y alcanza presión máxima cerca de 50%.
    overfit = _clip((relative_gap - 0.10) / 0.40)
    saturation = max(
        (module.activation.saturation_ratio for module in modules if module.activation.usage > 0),
        default=0.0,
    )
    return DiagnosticSnapshot(
        GlobalDiagnostic(
            global_step=global_step,
            task_id=task_id,
            train_loss=train_loss,
            validation_loss=validation_loss,
            loss_slope=slope,
            plateau=plateau,
            overfit=overfit,
            novelty=_clip(novelty),
            interference=_clip(interference),
            forgetting=_clip(forgetting),
            saturation=_clip(saturation),
            budget_pressure=_clip((parameter_count(model) / hard_parameter_cap - 0.50) / 0.50),
            recent_actions=recent_actions,
        ),
        tuple(modules),
    )


def _representations_and_loss(
    model: DynamicMLP, observations: Tensor, targets: Tensor
) -> tuple[dict[str, Tensor], float]:
    flattened = model.flatten(observations)
    hidden = model.activation(model.hidden(flattened)) * model.hidden_mask
    representations: dict[str, Tensor] = {"hidden": hidden}
    current = hidden
    for index, block in enumerate(model.blocks):
        next_value = block(current)
        representations[f"blocks.{index}"] = next_value - current
        current = next_value
    if model.second_hidden is not None:
        current = model.activation2(model.second_hidden(current))
    logits = model.output(current)
    return representations, float(nn.functional.cross_entropy(logits, targets).item())


def _module_values(
    runtime_path: str | None,
    cohort_indices: tuple[int, ...],
    representations: dict[str, Tensor],
) -> Tensor:
    path = runtime_path or "hidden"
    values = representations[path]
    if path == "hidden" and cohort_indices:
        valid = tuple(index for index in cohort_indices if index < values.shape[1])
        if not valid:
            return values[:, :0]
        return values[:, list(valid)]
    return values


def _capacity_activation(values: Tensor) -> ActivationStatistics:
    if values.numel() == 0 or values.shape[-1] == 0:
        return ActivationStatistics(0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0)
    summary = summarize_activation(values)
    centered = values.float() - values.float().mean(dim=0, keepdim=True)
    singular = torch.linalg.svdvals(centered)
    energy = singular.square()
    effective_rank = float((energy.sum().square() / (energy.square().sum() + 1e-12)).item())
    unit_usage = float((values.abs().amax(dim=0) > 1e-8).float().mean().item())
    # Una cohorte está presionada si casi todas sus unidades participan, aunque la
    # dimensionalidad intrínseca del batch sea menor que el ancho disponible.
    active_units = max(1, round(unit_usage * values.shape[1]))
    effective_capacity = min(values.shape[0], active_units)
    saturation = max(_clip(effective_rank / max(1, effective_capacity)), unit_usage)
    return replace(summary, saturation_ratio=saturation, usage=unit_usage)


def _interventional_importance(
    model: DynamicMLP,
    runtime_path: str | None,
    cohort_indices: tuple[int, ...],
    lifecycle_state: str,
    observations: Tensor,
    targets: Tensor,
    baseline_loss: float,
) -> float:
    dormant = lifecycle_state == ModuleLifecycleState.DORMANT.value
    with torch.inference_mode():
        if (runtime_path or "hidden") == "hidden":
            valid = [index for index in cohort_indices if index < model.hidden_width]
            if not valid:
                return 0.0
            previous = model.hidden_mask[valid].clone()
            model.hidden_mask[valid] = 1.0 if dormant else 0.0
            try:
                counterfactual = float(
                    nn.functional.cross_entropy(model(observations), targets).item()
                )
            finally:
                model.hidden_mask[valid] = previous
        else:
            path = runtime_path
            if path is None or path not in dict(model.named_modules()):
                return 0.0
            block = dict(model.named_modules())[path]
            active_gate = getattr(block, "active_gate", None)
            if not isinstance(active_gate, Tensor):
                return 0.0
            previous = active_gate.clone()
            active_gate.fill_(1.0 if dormant else 0.0)
            try:
                counterfactual = float(
                    nn.functional.cross_entropy(model(observations), targets).item()
                )
            finally:
                active_gate.copy_(previous)
    delta = baseline_loss - counterfactual if dormant else counterfactual - baseline_loss
    return max(-1.0, min(1.0, delta / max(0.05, baseline_loss)))


def _module_cost(
    model: DynamicMLP, runtime_path: str | None, cohort_indices: tuple[int, ...]
) -> ModuleCost:
    path = runtime_path or "hidden"
    if path == "hidden":
        units = len(cohort_indices)
        count = units * (model.input_features + 1 + model.consumer_width)
        flops = 2 * units * (model.input_features + model.consumer_width)
    else:
        module = dict(model.named_modules()).get(path)
        count = sum(parameter.numel() for parameter in module.parameters()) if module else 0
        width = model.hidden_width
        flops = 4 * width * width
    return ModuleCost(count, count, flops, count * next(model.parameters()).element_size())


def _redundancy(values: Tensor) -> float:
    if values.ndim != 2 or values.shape[1] < 2 or values.numel() == 0:
        return 0.0
    if float(values.abs().max().item()) <= 1e-8:
        return 1.0
    centered = values.float() - values.float().mean(dim=0, keepdim=True)
    normalized = centered / (centered.norm(dim=0, keepdim=True) + 1e-8)
    correlation = normalized.T @ normalized
    off_diagonal = correlation.abs().sum() - correlation.diag().abs().sum()
    pairs = values.shape[1] * (values.shape[1] - 1)
    return _clip(float((off_diagonal / max(1, pairs)).item()))


def _plateau_and_slope(history: tuple[float, ...], current: float) -> tuple[float, float]:
    recent = (*history[-4:], current)
    if len(recent) < 3:
        return 0.0, 0.0
    x_mean = (len(recent) - 1) / 2
    y_mean = sum(recent) / len(recent)
    numerator = sum((index - x_mean) * (value - y_mean) for index, value in enumerate(recent))
    denominator = sum((index - x_mean) ** 2 for index in range(len(recent)))
    slope = numerator / max(denominator, 1e-12)
    relative_progress = max(0.0, -slope / max(abs(y_mean), 1e-8))
    plateau = math.exp(-relative_progress / 0.015)
    return _clip(plateau), slope


def _clip(value: float) -> float:
    return max(0.0, min(1.0, value))
