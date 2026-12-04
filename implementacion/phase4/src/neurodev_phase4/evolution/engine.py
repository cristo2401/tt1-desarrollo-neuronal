"""Outer loop determinista: factibilidad, Pareto/rank, elitismo, mutación e islas."""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from typing import Any

from neurodev_phase4.evaluation.fitness import GenomeEvaluation
from neurodev_phase4.evaluation.scenario_bundle import ScenarioSchedule
from neurodev_phase4.evaluation.serialization import (
    evaluation_from_dict,
    evaluation_to_dict,
)
from neurodev_phase4.evaluation.task_families import TaskPartition
from neurodev_phase4.evolution.archive import QDArchive
from neurodev_phase4.evolution.diversity import (
    effective_lineage_count,
    genotype_diversity,
    phenotype_diversity,
)
from neurodev_phase4.genome.operators import (
    MutationReport,
    gaussian_mutation,
    initial_perturbation,
)
from neurodev_phase4.genome.representation import GenomeBlock, TypedGenome, zero_founder
from neurodev_phase4.lineage.genealogy import Genealogy
from neurodev_phase4.population.migration import MigrationRecord, migrate_ring
from neurodev_phase4.population.selection import (
    assign_pareto_ranks,
    rank_select,
    ranked,
)
from neurodev_phase4.population.state import Island, Population


@dataclass(frozen=True, slots=True)
class EvolutionConfig:
    population_size: int = 16
    islands: int = 4
    genomes_per_island: int = 4
    elite_per_island: int = 1
    mutation_sigma: float = 0.10
    migration_interval: int = 5
    migrants_per_island: int = 1
    crossover_enabled: bool = False
    active_blocks: tuple[str, ...] = ("g_dev", "g_learn")
    migration_enabled: bool = True

    def __post_init__(self) -> None:
        if self.population_size != 16 or self.islands != 4:
            raise ValueError("Phase 4 freezes a 16-genome, four-island population")
        if self.genomes_per_island != 4 or self.elite_per_island != 1:
            raise ValueError("Phase 4 freezes 4 genomes and one elite per island")
        if self.crossover_enabled:
            raise ValueError("crossover is forbidden in Phase 4")
        parsed = tuple(GenomeBlock(value) for value in self.active_blocks)
        if not parsed or len(set(parsed)) != len(parsed):
            raise ValueError("active genome blocks must be non-empty and unique")
        if any(block not in {GenomeBlock.DEVELOPMENT, GenomeBlock.LEARN} for block in parsed):
            raise ValueError("Phase 4A only evolves development and learning blocks")

    @property
    def parsed_active_blocks(self) -> tuple[GenomeBlock, ...]:
        return tuple(GenomeBlock(value) for value in self.active_blocks)


@dataclass(frozen=True, slots=True)
class GenerationRecord:
    generation: int
    genome_ids: tuple[str, ...]
    best_scalar: float
    median_scalar: float
    viable_fraction: float
    genotype_diversity: float
    phenotype_diversity: float
    effective_lineages: float
    qd_cells: int


class EvolutionEngine:
    def __init__(self, seed: int, config: EvolutionConfig | None = None) -> None:
        self.seed = seed
        self.config = config or EvolutionConfig()
        self.mutation_rng = random.Random(seed + 1)
        self.selection_rng = random.Random(seed + 2)
        self.scenarios = ScenarioSchedule(seed + 3)
        self.genealogy = Genealogy()
        self.archive = QDArchive(3)
        self.mutation_records: list[MutationReport] = []
        self.migration_records: list[MigrationRecord] = []
        self.generation_history: list[GenerationRecord] = []
        self.hall_of_fame: list[str] = []
        self.completed_evaluations: dict[str, GenomeEvaluation] = {}
        self.pending_evaluations: list[str] = []
        self._id_counter = 0
        self.population = self._initial_population()

    def _initial_population(self) -> Population:
        islands: list[Island] = []
        for island_index in range(4):
            island_id = f"island-{island_index}"
            neutral = zero_founder(
                self._next_id("neutral", 0), f"lineage-{island_index}-neutral"
            )
            self.genealogy.register(neutral, island_id)
            genomes = [neutral]
            for _ in range(3):
                child, report = initial_perturbation(
                    neutral,
                    child_id=self._next_id("initial", 0),
                    rng=self.mutation_rng,
                    sigma=self.config.mutation_sigma,
                    blocks=self.config.parsed_active_blocks,
                )
                self.genealogy.register(child, island_id)
                self.mutation_records.append(report)
                genomes.append(child)
            islands.append(Island(island_id, tuple(genomes)))
        return Population("population-p4", 0, tuple(islands))

    def mark_evaluation_started(self, genome_id: str) -> None:
        if genome_id in self.completed_evaluations:
            raise ValueError("genome was already evaluated")
        if genome_id not in {genome.genome_id for genome in self.population.genomes}:
            raise KeyError(genome_id)
        if genome_id not in self.pending_evaluations:
            self.pending_evaluations.append(genome_id)

    def mark_evaluation_completed(self, evaluation: GenomeEvaluation) -> None:
        if evaluation.partition is not TaskPartition.EVO:
            raise ValueError("meta/test evaluation cannot enter evolutionary state")
        if evaluation.genome_id not in self.pending_evaluations:
            raise ValueError("evaluation was not marked pending")
        self.pending_evaluations.remove(evaluation.genome_id)
        self.completed_evaluations[evaluation.genome_id] = evaluation
        self.archive.update(evaluation)

    def commit_generation(
        self, evaluations: tuple[GenomeEvaluation, ...]
    ) -> Population:
        by_id = {evaluation.genome_id: evaluation for evaluation in evaluations}
        expected = {genome.genome_id for genome in self.population.genomes}
        if set(by_id) != expected:
            raise ValueError("generation evaluations do not match the active population")
        if any(evaluation.partition is not TaskPartition.EVO for evaluation in evaluations):
            raise ValueError("only T_EVO can commit a generation")
        for evaluation in evaluations:
            self.archive.update(evaluation)
        self._record_generation(evaluations)
        champion = max(
            evaluations, key=lambda evaluation: evaluation.fitness.scalar_control
        )
        self.hall_of_fame.append(champion.genome_id)
        previous_lineages = {genome.lineage_id for genome in self.population.genomes}
        new_generation = self.population.generation + 1
        new_islands: list[Island] = []
        for island in self.population.islands:
            island_evaluations = tuple(by_id[genome.genome_id] for genome in island.genomes)
            records = ranked(assign_pareto_ranks(island_evaluations))
            first_front = tuple(record for record in records if record.pareto_rank == 0)
            elite_record = max(
                first_front,
                key=lambda record: (record.scalar_control, record.phenotype_novelty),
            )
            elite_parent = island.genome(elite_record.genome_id)
            elite = self._elite_copy(elite_parent, new_generation)
            self.genealogy.register(elite, island.island_id)
            children = [elite]
            for _ in range(3):
                parent_record = rank_select(records, self.selection_rng)
                parent = island.genome(parent_record.genome_id)
                child, mutation = gaussian_mutation(
                    parent,
                    child_id=self._next_id("mutant", new_generation),
                    generation=new_generation,
                    rng=self.mutation_rng,
                    sigma=self.config.mutation_sigma,
                    blocks=self.config.parsed_active_blocks,
                )
                self.genealogy.register(child, island.island_id)
                self.mutation_records.append(mutation)
                children.append(child)
            new_islands.append(Island(island.island_id, tuple(children), elite.genome_id))
        self.population = Population(
            self.population.population_id, new_generation, tuple(new_islands)
        )
        if (
            self.config.migration_enabled
            and new_generation % self.config.migration_interval == 0
        ):
            source_ids = {
                island.island_id: island.elite_genome_id or ""
                for island in self.population.islands
            }
            worst_ids = {
                island.island_id: island.genomes[-1].genome_id
                for island in self.population.islands
            }
            self.population, migration_records = migrate_ring(
                self.population, source_ids, worst_ids, self._next_id
            )
            self.migration_records.extend(migration_records)
            for island in self.population.islands:
                for genome in island.genomes:
                    is_new_migrant = (
                        genome.birth_operation == "MIGRATION_COPY"
                        and genome.genome_id not in self.genealogy.records
                    )
                    if is_new_migrant:
                        self.genealogy.register(genome, island.island_id)
        active_lineages = {genome.lineage_id for genome in self.population.genomes}
        self.genealogy.record_extinctions(
            new_generation, previous_lineages, active_lineages
        )
        self.completed_evaluations = {}
        self.pending_evaluations = []
        return self.population

    def _elite_copy(self, parent: TypedGenome, generation: int) -> TypedGenome:
        return TypedGenome(
            self._next_id("elite", generation),
            parent.lineage_id,
            generation,
            parent.values,
            (parent.genome_id,),
            "ELITE_COPY",
            parent.schema_version,
        )

    def _record_generation(self, evaluations: tuple[GenomeEvaluation, ...]) -> None:
        scalars = sorted(evaluation.fitness.scalar_control for evaluation in evaluations)
        viable = sum(evaluation.fitness.feasible for evaluation in evaluations) / len(
            evaluations
        )
        descriptors = tuple(evaluation.phenotype_mean for evaluation in evaluations)
        self.generation_history.append(
            GenerationRecord(
                self.population.generation,
                tuple(genome.genome_id for genome in self.population.genomes),
                scalars[-1],
                (scalars[7] + scalars[8]) / 2,
                viable,
                genotype_diversity(self.population.genomes),
                phenotype_diversity(descriptors),
                effective_lineage_count(self.population.genomes),
                len(self.archive.cells),
            )
        )

    def _next_id(self, prefix: str, generation: int) -> str:
        self._id_counter += 1
        return f"{prefix}-g{generation:03d}-{self._id_counter:06d}"

    def state_summary(self) -> dict[str, Any]:
        return {
            "generation": self.population.generation,
            "population": len(self.population.genomes),
            "islands": len(self.population.islands),
            "lineage_records": len(self.genealogy.records),
            "mutation_records": len(self.mutation_records),
            "migration_records": len(self.migration_records),
            "qd_cells": len(self.archive.cells),
            "crossover_enabled": self.config.crossover_enabled,
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "config": asdict(self.config),
            "population": self.population.to_dict(),
            "mutation_rng_state": self.mutation_rng.getstate(),
            "selection_rng_state": self.selection_rng.getstate(),
            "scenario_schedule": self.scenarios.state_dict(),
            "genealogy": self.genealogy.state_dict(),
            "archive": self.archive.state_dict(),
            "mutation_records": [
                {
                    "parent_id": record.parent_id,
                    "child_id": record.child_id,
                    "sigma": record.sigma,
                    "changed_blocks": tuple(
                        block.value for block in record.changed_blocks
                    ),
                    "mutated_gene_ids": record.mutated_gene_ids,
                    "noise_vector_hash": record.noise_vector_hash,
                    "clipped_values": record.clipped_values,
                }
                for record in self.mutation_records
            ],
            "migration_records": [asdict(record) for record in self.migration_records],
            "generation_history": [
                asdict(record) for record in self.generation_history
            ],
            "hall_of_fame": self.hall_of_fame,
            "completed_evaluations": {
                genome_id: evaluation_to_dict(evaluation)
                for genome_id, evaluation in self.completed_evaluations.items()
            },
            "pending_evaluations": self.pending_evaluations,
            "id_counter": self._id_counter,
        }

    @classmethod
    def from_state_dict(cls, payload: dict[str, Any]) -> EvolutionEngine:
        engine = cls.__new__(cls)
        engine.seed = int(payload["seed"])
        engine.config = EvolutionConfig(**payload["config"])
        engine.mutation_rng = random.Random()
        engine.mutation_rng.setstate(payload["mutation_rng_state"])
        engine.selection_rng = random.Random()
        engine.selection_rng.setstate(payload["selection_rng_state"])
        engine.scenarios = ScenarioSchedule(engine.seed + 3)
        engine.scenarios.load_state_dict(payload["scenario_schedule"])
        engine.genealogy = Genealogy.from_state_dict(payload["genealogy"])
        engine.archive = QDArchive.from_state_dict(payload["archive"])
        from neurodev_phase4.genome.representation import GenomeBlock

        engine.mutation_records = [
            MutationReport(
                parent_id=str(item["parent_id"]),
                child_id=str(item["child_id"]),
                sigma=float(item["sigma"]),
                changed_blocks=tuple(
                    GenomeBlock(value) for value in item["changed_blocks"]
                ),
                mutated_gene_ids=tuple(
                    str(value) for value in item["mutated_gene_ids"]
                ),
                noise_vector_hash=str(item["noise_vector_hash"]),
                clipped_values=int(item["clipped_values"]),
            )
            for item in payload["mutation_records"]
        ]
        engine.migration_records = [
            MigrationRecord(**item) for item in payload["migration_records"]
        ]
        engine.generation_history = [
            GenerationRecord(**item) for item in payload["generation_history"]
        ]
        engine.hall_of_fame = [str(value) for value in payload["hall_of_fame"]]
        engine.completed_evaluations = {
            str(genome_id): evaluation_from_dict(evaluation)
            for genome_id, evaluation in payload["completed_evaluations"].items()
        }
        engine.pending_evaluations = [
            str(value) for value in payload["pending_evaluations"]
        ]
        engine._id_counter = int(payload["id_counter"])
        engine.population = Population.from_dict(payload["population"])
        return engine
