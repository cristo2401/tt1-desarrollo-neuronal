"""Viabilidad, ganancia potencial y diversidad de una nube local de mutantes."""

from __future__ import annotations

from dataclasses import dataclass

from neurodev_phase4.evaluation.fitness import PhenotypeDescriptor
from neurodev_phase4.evolution.diversity import phenotype_diversity


@dataclass(frozen=True, slots=True)
class MutantOutcome:
    quality: float
    phenotype: PhenotypeDescriptor


@dataclass(frozen=True, slots=True)
class EvolvabilityReport:
    parent_genome_id: str
    mutants: int
    viability: float
    potential_gain: float
    phenotype_diversity: float


def evolvability_metrics(
    parent_genome_id: str,
    parent_quality: float,
    outcomes: tuple[MutantOutcome, ...],
    minimum_quality: float,
) -> EvolvabilityReport:
    if not outcomes:
        raise ValueError("evolvability requires mutant outcomes")
    viability = sum(outcome.quality >= minimum_quality for outcome in outcomes) / len(
        outcomes
    )
    gain = sum(max(0.0, outcome.quality - parent_quality) for outcome in outcomes) / len(
        outcomes
    )
    diversity = phenotype_diversity(tuple(outcome.phenotype for outcome in outcomes))
    return EvolvabilityReport(
        parent_genome_id, len(outcomes), viability, gain, diversity
    )
