"""Presiones separadas de crecimiento y poda."""

from __future__ import annotations

from dataclasses import dataclass

from neurodev_phase3.organism.diagnostics import GlobalDiagnostic, ModuleDiagnostic


@dataclass(frozen=True, slots=True)
class GrowthWeights:
    plateau: float = 0.30
    novelty: float = 0.20
    interference: float = 0.20
    saturation: float = 0.20
    overfit: float = 0.35
    budget: float = 0.25


@dataclass(frozen=True, slots=True)
class PruneWeights:
    unused: float = 0.30
    redundancy: float = 0.25
    importance: float = 0.35
    budget: float = 0.20
    protection: float = 1.0


DEFAULT_GROWTH_WEIGHTS = GrowthWeights()
DEFAULT_PRUNE_WEIGHTS = PruneWeights()


def growth_pressure(
    state: GlobalDiagnostic,
    weights: GrowthWeights = DEFAULT_GROWTH_WEIGHTS,
) -> float:
    score = (
        weights.plateau * state.plateau
        + weights.novelty * state.novelty
        + weights.interference * state.interference
        + weights.saturation * state.saturation
        - weights.overfit * state.overfit
        - weights.budget * state.budget_pressure
    )
    return max(0.0, min(1.0, score))


def prune_pressure(
    module: ModuleDiagnostic,
    budget_pressure: float,
    weights: PruneWeights = DEFAULT_PRUNE_WEIGHTS,
) -> float:
    normalized_importance = max(-1.0, min(1.0, module.interventional_importance))
    score = (
        weights.unused * (1 - module.activation.usage)
        + weights.redundancy * module.redundancy
        - weights.importance * normalized_importance
        + weights.budget * budget_pressure
        - weights.protection * float(module.protected)
    )
    return max(0.0, min(1.0, score))
