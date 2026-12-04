"""Términos del router calculables por separado del task loss."""

from __future__ import annotations

from itertools import pairwise

import torch
from torch import Tensor


def balance_regularizer(probabilities: Tensor) -> Tensor:
    if probabilities.ndim == 1:
        mean = probabilities
    else:
        mean = probabilities.mean(dim=0)
    target = torch.full_like(mean, 1.0 / mean.numel())
    return (mean - target).square().sum()


def cost_regularizer(flops_active: int, flops_budget: int) -> float:
    if flops_active < 0 or flops_budget <= 0:
        raise ValueError("invalid FLOPs for cost regularizer")
    return flops_active / flops_budget


def switching_regularizer(selections: tuple[tuple[int, ...], ...]) -> float:
    if len(selections) < 2:
        return 0.0
    changes = sum(left != right for left, right in pairwise(selections))
    return changes / (len(selections) - 1)
