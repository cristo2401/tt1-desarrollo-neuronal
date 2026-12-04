"""Agregados de routing por ventana, sin almacenar trazas masivas."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import pairwise


@dataclass(frozen=True, slots=True)
class RoutingDiagnostics:
    utilization: tuple[float, ...]
    entropy: float
    switch_rate: float
    active_fraction: float
    conditional_compute_ratio: float
    collapsed: bool


def summarize_routes(
    selections: tuple[tuple[int, ...], ...],
    mean_probabilities: tuple[float, ...],
    *,
    flops_active: tuple[int, ...],
    flops_all: int,
) -> RoutingDiagnostics:
    if not selections or flops_all <= 0:
        raise ValueError("routing diagnostics require observations and positive FLOPs")
    modules = len(mean_probabilities)
    counts = [0] * modules
    for selected in selections:
        for index in selected:
            counts[index] += 1
    utilization = tuple(count / len(selections) for count in counts)
    entropy = -sum(
        probability * math.log(probability)
        for probability in mean_probabilities
        if probability > 0
    )
    switches = sum(left != right for left, right in pairwise(selections))
    switch_rate = switches / max(1, len(selections) - 1)
    active_fraction = sum(len(selected) / modules for selected in selections) / len(
        selections
    )
    ccr = sum(flops_active) / len(flops_active) / flops_all
    collapsed = max(utilization) > 0.95 and sum(value > 0.05 for value in utilization) == 1
    return RoutingDiagnostics(
        utilization, entropy, switch_rate, active_fraction, ccr, collapsed
    )


def balance_loss(probabilities: tuple[float, ...]) -> float:
    target = 1.0 / len(probabilities)
    return sum((probability - target) ** 2 for probability in probabilities)
