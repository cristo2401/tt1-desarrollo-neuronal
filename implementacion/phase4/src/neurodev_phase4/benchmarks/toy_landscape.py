"""Paisaje conocido para probar el motor evolutivo, no la hipótesis neuronal."""

from __future__ import annotations

import math

from neurodev_phase4.evaluation.fitness import (
    GenomeEvaluation,
    LifetimeCost,
    LifetimeResult,
    PhenotypeDescriptor,
    StabilityRecord,
    aggregate_lifetimes,
)
from neurodev_phase4.evaluation.task_families import TaskPartition
from neurodev_phase4.population.state import Population


def toy_evaluations(
    population: Population, target: tuple[float, ...] | None = None
) -> tuple[GenomeEvaluation, ...]:
    optimum = target or (0.5,) * 44 + (0.0,) * 20
    evaluations: list[GenomeEvaluation] = []
    for genome in population.genomes:
        squared_distance = sum(
            (value - desired) ** 2
            for value, desired in zip(genome.values, optimum, strict=True)
        )
        quality = math.exp(-squared_distance / 44)
        active_mean = sum(abs(value) for value in genome.values[:44]) / 44
        descriptor = PhenotypeDescriptor(
            min(1.0, 0.3 + active_mean),
            active_mean * 4,
            active_mean * 2,
            active_mean,
            1.0 / (0.1 + active_mean),
            min(0.5, active_mean),
            1.0 + min(1.0, active_mean),
            active_mean,
            1.0 - quality,
            quality,
            0.0,
        )
        result = LifetimeResult(
            genome.genome_id,
            f"toy-{genome.genome_id}",
            f"toy-g{population.generation}",
            TaskPartition.EVO,
            quality,
            quality,
            quality,
            LifetimeCost(0.2 + active_mean * 0.1, 0.0, 0.2, 0.0),
            StabilityRecord(),
            descriptor,
        )
        evaluations.append(
            aggregate_lifetimes(
                genome.genome_id, population.generation, (result,)
            )
        )
    return tuple(evaluations)
