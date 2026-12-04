"""Fitness vectorial, factibilidad primero y scalarización de control."""

from __future__ import annotations

import math
from dataclasses import dataclass

from neurodev_phase4.evaluation.task_families import TaskPartition


@dataclass(frozen=True, slots=True)
class PhenotypeDescriptor:
    final_parameter_ratio: float
    growth_count: float
    prune_count: float
    dormant_count: float
    first_growth_step: float
    mean_replay_ratio: float
    mean_lr_multiplier: float
    sample_weight_entropy: float
    forgetting: float
    adaptation_auc: float
    rollback_rate: float

    def vector(self) -> tuple[float, ...]:
        return (
            self.final_parameter_ratio,
            self.growth_count,
            self.prune_count,
            self.dormant_count,
            self.first_growth_step,
            self.mean_replay_ratio,
            self.mean_lr_multiplier,
            self.sample_weight_entropy,
            self.forgetting,
            self.adaptation_auc,
            self.rollback_rate,
        )


@dataclass(frozen=True, slots=True)
class LifetimeCost:
    active_parameter_ratio: float
    peak_vram_ratio: float
    flops_ratio: float
    gpu_seconds_ratio: float

    @property
    def normalized(self) -> float:
        return (
            0.25 * self.active_parameter_ratio
            + 0.25 * self.peak_vram_ratio
            + 0.25 * self.flops_ratio
            + 0.25 * self.gpu_seconds_ratio
        )


@dataclass(frozen=True, slots=True)
class StabilityRecord:
    non_finite_events: int = 0
    budget_violations: int = 0
    failed_births: int = 0
    rollbacks: int = 0
    oscillations: int = 0
    invalid_proposals: int = 0
    destructive_prunes: int = 0
    checkpoint_corrupt: bool = False
    lifetime_complete: bool = True

    @property
    def feasible(self) -> bool:
        return (
            self.non_finite_events == 0
            and self.budget_violations == 0
            and self.failed_births == 0
            and not self.checkpoint_corrupt
            and self.lifetime_complete
        )

    @property
    def penalty(self) -> float:
        return float(
            10 * self.non_finite_events
            + 10 * self.budget_violations
            + 10 * self.failed_births
            + self.rollbacks
            + self.oscillations
            + self.invalid_proposals
            + 2 * self.destructive_prunes
            + 10 * int(self.checkpoint_corrupt)
            + 10 * int(not self.lifetime_complete)
        )


@dataclass(frozen=True, slots=True)
class LifetimeResult:
    genome_id: str
    organism_id: str
    scenario_id: str
    partition: TaskPartition
    performance: float
    adaptation: float
    retention: float
    cost: LifetimeCost
    stability: StabilityRecord
    phenotype: PhenotypeDescriptor

    def __post_init__(self) -> None:
        numeric = (
            self.performance,
            self.adaptation,
            self.retention,
            self.cost.normalized,
            *self.phenotype.vector(),
        )
        if not all(math.isfinite(value) for value in numeric):
            raise ValueError("lifetime result contains non-finite metrics")


@dataclass(frozen=True, slots=True)
class FitnessVector:
    performance: float
    adaptation: float
    retention: float
    negative_cost: float
    negative_instability: float
    feasible: bool

    @property
    def objectives(self) -> tuple[float, ...]:
        return (
            self.performance,
            self.adaptation,
            self.retention,
            self.negative_cost,
            self.negative_instability,
        )

    @property
    def scalar_control(self) -> float:
        return (
            0.30 * self.performance
            + 0.25 * self.adaptation
            + 0.20 * self.retention
            + 0.15 * self.negative_cost
            + 0.10 * self.negative_instability
        )


@dataclass(frozen=True, slots=True)
class GenomeEvaluation:
    genome_id: str
    generation: int
    partition: TaskPartition
    results: tuple[LifetimeResult, ...]
    fitness: FitnessVector
    phenotype_mean: PhenotypeDescriptor
    fitness_variance: float


def aggregate_lifetimes(
    genome_id: str, generation: int, results: tuple[LifetimeResult, ...]
) -> GenomeEvaluation:
    if not results:
        raise ValueError("genome evaluation requires lifetime replicas")
    if {result.genome_id for result in results} != {genome_id}:
        raise ValueError("lifetime results belong to different genomes")
    partitions = {result.partition for result in results}
    if len(partitions) != 1:
        raise ValueError("cannot aggregate across task partitions")
    performance = _mean(tuple(result.performance for result in results))
    adaptation = _mean(tuple(result.adaptation for result in results))
    retention = _mean(tuple(result.retention for result in results))
    cost = _mean(tuple(result.cost.normalized for result in results))
    instability = _mean(tuple(result.stability.penalty for result in results))
    feasible = all(result.stability.feasible for result in results)
    fitness = FitnessVector(
        performance,
        adaptation,
        retention,
        -cost,
        -instability,
        feasible,
    )
    vectors = tuple(result.phenotype.vector() for result in results)
    descriptor = PhenotypeDescriptor(
        *tuple(_mean(tuple(vector[index] for vector in vectors)) for index in range(11))
    )
    variance = _mean(
        tuple((result.performance - performance) ** 2 for result in results)
    )
    return GenomeEvaluation(
        genome_id,
        generation,
        next(iter(partitions)),
        results,
        fitness,
        descriptor,
        variance,
    )


def dominates(first: FitnessVector, second: FitnessVector) -> bool:
    if first.feasible and not second.feasible:
        return True
    if not first.feasible:
        return False
    if not second.feasible:
        return False
    pairs = zip(first.objectives, second.objectives, strict=True)
    weak = all(left >= right for left, right in pairs)
    pairs = zip(first.objectives, second.objectives, strict=True)
    strict = any(left > right for left, right in pairs)
    return weak and strict


def _mean(values: tuple[float, ...]) -> float:
    return sum(values) / len(values)
