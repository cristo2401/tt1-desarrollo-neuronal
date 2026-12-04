from __future__ import annotations

import pytest

from neurodev_phase4.evaluation.fitness import (
    FitnessVector,
    LifetimeCost,
    LifetimeResult,
    PhenotypeDescriptor,
    StabilityRecord,
    aggregate_lifetimes,
    dominates,
)
from neurodev_phase4.evaluation.task_families import TaskPartition


def _descriptor(value: float = 0.5) -> PhenotypeDescriptor:
    return PhenotypeDescriptor(*((value,) * 11))


def _result(
    scenario: str, performance: float, stability: StabilityRecord | None = None
) -> LifetimeResult:
    if stability is None:
        stability = StabilityRecord()
    return LifetimeResult(
        "g0",
        f"organism-{scenario}",
        scenario,
        TaskPartition.EVO,
        performance,
        0.6,
        0.7,
        LifetimeCost(0.2, 0.0, 0.2, 0.0),
        stability,
        _descriptor(),
    )


def test_genome_evaluation_aggregates_replicas_and_variance() -> None:
    evaluation = aggregate_lifetimes("g0", 0, (_result("a", 0.4), _result("b", 0.8)))
    assert evaluation.fitness.performance == pytest.approx(0.6)
    assert evaluation.fitness_variance > 0


def test_pareto_dominance() -> None:
    strong = FitnessVector(0.8, 0.8, 0.8, -0.2, 0.0, True)
    weak = FitnessVector(0.7, 0.7, 0.7, -0.3, -1.0, True)
    assert dominates(strong, weak)
    assert not dominates(weak, strong)


def test_infeasible_never_beats_feasible() -> None:
    feasible = FitnessVector(0.1, 0.1, 0.1, -1.0, -10.0, True)
    infeasible = FitnessVector(1.0, 1.0, 1.0, 0.0, 0.0, False)
    assert dominates(feasible, infeasible)
    assert not dominates(infeasible, feasible)


def test_budget_violation_makes_aggregate_infeasible() -> None:
    bad = _result("bad", 1.0, StabilityRecord(budget_violations=1))
    evaluation = aggregate_lifetimes("g0", 0, (bad,))
    assert not evaluation.fitness.feasible
