"""Pesos positivos normalizados para no alterar inadvertidamente la escala de loss."""

from __future__ import annotations

import torch
from torch import Tensor


def normalized_sample_weights(
    labels: Tensor,
    group_weights: tuple[tuple[int, float], ...],
    *,
    minimum: float = 0.25,
    maximum: float = 4.0,
) -> Tensor:
    mapping = dict(group_weights)
    raw = torch.tensor(
        [max(minimum, min(maximum, mapping.get(int(label), 1.0))) for label in labels],
        dtype=torch.float32,
        device=labels.device,
    )
    if raw.numel() == 0:
        return raw
    return raw / raw.mean()


def apply_lr_multiplier(
    optimizer_param_groups: list[dict[str, object]],
    base_learning_rates: tuple[float, ...],
    multiplier: float,
) -> None:
    if len(optimizer_param_groups) != len(base_learning_rates):
        raise ValueError("one base learning rate is required per parameter group")
    if not 0.5 <= multiplier <= 2.0:
        raise ValueError("learning-rate multiplier is outside Phase 3 bounds")
    for group, base_lr in zip(optimizer_param_groups, base_learning_rates, strict=True):
        group["lr"] = base_lr * multiplier
