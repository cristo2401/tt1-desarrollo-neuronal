"""Evaluación serial de réplicas; el runner de vida se inyecta explícitamente."""

from __future__ import annotations

from collections.abc import Callable

from neurodev_phase4.evaluation.fitness import (
    GenomeEvaluation,
    LifetimeResult,
    aggregate_lifetimes,
)
from neurodev_phase4.evaluation.scenario_bundle import Scenario, ScenarioBundle
from neurodev_phase4.evaluation.task_families import TaskPartition
from neurodev_phase4.genome.birth import BirthSpec, OrganismInstance, birth_organism
from neurodev_phase4.genome.representation import TypedGenome

LifetimeRunner = Callable[[OrganismInstance, Scenario], LifetimeResult]


class GenomeEvaluator:
    def evaluate(
        self,
        genome: TypedGenome,
        bundle: ScenarioBundle,
        runner: LifetimeRunner,
    ) -> GenomeEvaluation:
        results: list[LifetimeResult] = []
        for scenario in bundle.scenarios:
            organism = birth_organism(
                genome,
                BirthSpec(
                    birth_id=f"{genome.genome_id}-{scenario.scenario_id}",
                    birth_seed=scenario.streams.birth,
                    replay_seed=scenario.streams.replay,
                ),
            )
            result = runner(organism, scenario)
            if result.genome_id != genome.genome_id:
                raise ValueError("runner returned a result for another genome")
            if result.scenario_id != scenario.scenario_id:
                raise ValueError("runner returned a result for another scenario")
            results.append(result)
        return aggregate_lifetimes(genome.genome_id, genome.generation, tuple(results))

    @staticmethod
    def require_selection_evidence(evaluation: GenomeEvaluation) -> None:
        if evaluation.partition is not TaskPartition.EVO:
            raise ValueError("only T_EVO evaluations can influence selection")
