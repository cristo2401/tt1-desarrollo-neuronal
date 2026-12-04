"""Selección top-k que nunca excede el presupuesto activo declarado."""

from __future__ import annotations

import torch
from torch import Tensor


def budgeted_topk(
    probabilities: Tensor,
    costs: tuple[int, ...],
    *,
    top_k: int,
    budget: int,
) -> tuple[int, ...]:
    if probabilities.ndim != 1 or probabilities.numel() != len(costs):
        raise ValueError("probabilities and costs disagree")
    if not 1 <= top_k <= len(costs) or budget <= 0:
        raise ValueError("invalid top-k or routing budget")
    order = torch.argsort(probabilities, descending=True).tolist()
    selected: list[int] = []
    spent = 0
    for raw_index in order:
        index = int(raw_index)
        if len(selected) >= top_k:
            break
        if spent + costs[index] <= budget:
            selected.append(index)
            spent += costs[index]
    if not selected:
        affordable = [index for index, cost in enumerate(costs) if cost <= budget]
        if not affordable:
            raise ValueError("no route fits the active compute budget")
        selected.append(max(affordable, key=lambda index: float(probabilities[index])))
    return tuple(selected)


def selection_mask(size: int, selected: tuple[int, ...], device: torch.device) -> Tensor:
    mask = torch.zeros(size, dtype=torch.bool, device=device)
    mask[list(selected)] = True
    return mask
