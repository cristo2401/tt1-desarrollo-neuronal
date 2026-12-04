"""Factibilidad, frentes de Pareto y selección probabilística por ranking."""

from __future__ import annotations

import random
from dataclasses import dataclass

from neurodev_phase4.evaluation.fitness import GenomeEvaluation, dominates


@dataclass(frozen=True, slots=True)
class ParetoRecord:
    genome_id: str
    pareto_rank: int
    phenotype_novelty: float
    scalar_control: float


def assign_pareto_ranks(
    evaluations: tuple[GenomeEvaluation, ...],
) -> tuple[ParetoRecord, ...]:
    if not evaluations:
        raise ValueError("Pareto ranking requires evaluations")
    remaining = {evaluation.genome_id: evaluation for evaluation in evaluations}
    rank = 0
    records: list[ParetoRecord] = []
    while remaining:
        front = [
            evaluation
            for evaluation in remaining.values()
            if not any(
                dominates(other.fitness, evaluation.fitness)
                for other in remaining.values()
                if other.genome_id != evaluation.genome_id
            )
        ]
        for evaluation in sorted(front, key=lambda item: item.genome_id):
            records.append(
                ParetoRecord(
                    evaluation.genome_id,
                    rank,
                    _phenotype_novelty(evaluation, evaluations),
                    evaluation.fitness.scalar_control,
                )
            )
            remaining.pop(evaluation.genome_id)
        rank += 1
    return tuple(records)


def ranked(records: tuple[ParetoRecord, ...]) -> tuple[ParetoRecord, ...]:
    return tuple(
        sorted(
            records,
            key=lambda item: (
                item.pareto_rank,
                -item.phenotype_novelty,
                -item.scalar_control,
                item.genome_id,
            ),
        )
    )


def rank_select(records: tuple[ParetoRecord, ...], rng: random.Random) -> ParetoRecord:
    ordered = ranked(records)
    weights = tuple(range(len(ordered), 0, -1))
    threshold = rng.uniform(0.0, float(sum(weights)))
    cumulative = 0.0
    for record, weight in zip(ordered, weights, strict=True):
        cumulative += weight
        if threshold <= cumulative:
            return record
    return ordered[-1]


def _phenotype_novelty(
    target: GenomeEvaluation, evaluations: tuple[GenomeEvaluation, ...]
) -> float:
    others = [
        evaluation
        for evaluation in evaluations
        if evaluation.genome_id != target.genome_id
    ]
    if not others:
        return 0.0
    target_vector = target.phenotype_mean.vector()
    distances = []
    for other in others:
        distances.append(
            sum(
                (left - right) ** 2
                for left, right in zip(
                    target_vector, other.phenotype_mean.vector(), strict=True
                )
            )
            ** 0.5
        )
    return float(sum(distances) / len(distances))
