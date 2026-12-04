"""Migración ring de genotipos; nunca transporta organismos adultos."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

from neurodev_phase4.genome.representation import TypedGenome
from neurodev_phase4.population.state import Island, Population


@dataclass(frozen=True, slots=True)
class MigrationRecord:
    generation: int
    source_island: str
    destination_island: str
    source_genome_id: str
    migrant_genome_id: str | None
    replaced_genome_id: str | None
    status: str
    reason: str


def migrate_ring(
    population: Population,
    source_ids: dict[str, str],
    worst_non_elite_ids: dict[str, str],
    id_factory: Callable[[str, int], str],
    *,
    duplicate_tolerance: float = 1e-8,
) -> tuple[Population, tuple[MigrationRecord, ...]]:
    islands = population.islands
    updated: list[Island] = []
    records: list[MigrationRecord] = []
    for destination_index, destination in enumerate(islands):
        source = islands[(destination_index - 1) % len(islands)]
        source_genome = source.genome(source_ids[source.island_id])
        replace_id = worst_non_elite_ids[destination.island_id]
        if replace_id == destination.elite_genome_id:
            raise ValueError("migration cannot replace receiver elite")
        if any(
            _distance(source_genome, resident) <= duplicate_tolerance
            for resident in destination.genomes
        ):
            updated.append(destination)
            records.append(
                MigrationRecord(
                    population.generation,
                    source.island_id,
                    destination.island_id,
                    source_genome.genome_id,
                    None,
                    None,
                    "REJECTED",
                    "NEAR_DUPLICATE",
                )
            )
            continue
        migrant_id = id_factory("migrant", population.generation)
        migrant = TypedGenome(
            genome_id=migrant_id,
            lineage_id=source_genome.lineage_id,
            generation=source_genome.generation,
            values=source_genome.values,
            parent_ids=(source_genome.genome_id,),
            birth_operation="MIGRATION_COPY",
            schema_version=source_genome.schema_version,
        )
        residents = tuple(
            migrant if resident.genome_id == replace_id else resident
            for resident in destination.genomes
        )
        updated.append(Island(destination.island_id, residents, destination.elite_genome_id))
        records.append(
            MigrationRecord(
                population.generation,
                source.island_id,
                destination.island_id,
                source_genome.genome_id,
                migrant.genome_id,
                replace_id,
                "COMMITTED",
                "RING_HIGH_RANK_NOVEL",
            )
        )
    return (
        Population(population.population_id, population.generation, tuple(updated)),
        tuple(records),
    )


def _distance(first: TypedGenome, second: TypedGenome) -> float:
    return math.dist(first.values, second.values)
