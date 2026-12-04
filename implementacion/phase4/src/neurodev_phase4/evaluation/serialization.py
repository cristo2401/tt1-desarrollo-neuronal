"""Conversión explícita de evaluaciones a datos primitivos seguros."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from neurodev_phase4.evaluation.fitness import (
    FitnessVector,
    GenomeEvaluation,
    LifetimeCost,
    LifetimeResult,
    PhenotypeDescriptor,
    StabilityRecord,
)
from neurodev_phase4.evaluation.task_families import TaskPartition


def evaluation_to_dict(evaluation: GenomeEvaluation) -> dict[str, Any]:
    return {
        "genome_id": evaluation.genome_id,
        "generation": evaluation.generation,
        "partition": evaluation.partition.value,
        "results": [
            {
                "genome_id": result.genome_id,
                "organism_id": result.organism_id,
                "scenario_id": result.scenario_id,
                "partition": result.partition.value,
                "performance": result.performance,
                "adaptation": result.adaptation,
                "retention": result.retention,
                "cost": asdict(result.cost),
                "stability": asdict(result.stability),
                "phenotype": asdict(result.phenotype),
            }
            for result in evaluation.results
        ],
        "fitness": asdict(evaluation.fitness),
        "phenotype_mean": asdict(evaluation.phenotype_mean),
        "fitness_variance": evaluation.fitness_variance,
    }


def evaluation_from_dict(payload: dict[str, Any]) -> GenomeEvaluation:
    return GenomeEvaluation(
        genome_id=str(payload["genome_id"]),
        generation=int(payload["generation"]),
        partition=TaskPartition(payload["partition"]),
        results=tuple(
            LifetimeResult(
                genome_id=str(item["genome_id"]),
                organism_id=str(item["organism_id"]),
                scenario_id=str(item["scenario_id"]),
                partition=TaskPartition(item["partition"]),
                performance=float(item["performance"]),
                adaptation=float(item["adaptation"]),
                retention=float(item["retention"]),
                cost=LifetimeCost(**item["cost"]),
                stability=StabilityRecord(**item["stability"]),
                phenotype=PhenotypeDescriptor(**item["phenotype"]),
            )
            for item in payload["results"]
        ),
        fitness=FitnessVector(**payload["fitness"]),
        phenotype_mean=PhenotypeDescriptor(**payload["phenotype_mean"]),
        fitness_variance=float(payload["fitness_variance"]),
    )
