from __future__ import annotations

from neurodev_phase4.genome.representation import TypedGenome
from neurodev_phase4.population.migration import migrate_ring
from neurodev_phase4.population.state import Island, Population


def _population() -> Population:
    islands = []
    for island_index in range(4):
        genomes = tuple(
            TypedGenome(
                f"g-{island_index}-{member}",
                f"lineage-{island_index}",
                5,
                (0.2 * island_index + 0.01 * member,) * 64,
            )
            for member in range(4)
        )
        islands.append(Island(f"island-{island_index}", genomes, genomes[0].genome_id))
    return Population("population", 5, tuple(islands))


def test_migration_moves_genome_only() -> None:
    population = _population()
    counter = iter(range(100))
    migrated, records = migrate_ring(
        population,
        {island.island_id: island.genomes[0].genome_id for island in population.islands},
        {island.island_id: island.genomes[-1].genome_id for island in population.islands},
        lambda prefix, generation: f"{prefix}-{generation}-{next(counter)}",
    )
    assert all(record.status == "COMMITTED" for record in records)
    for before, after in zip(population.islands, migrated.islands, strict=True):
        assert after.elite_genome_id == before.elite_genome_id
        assert after.genomes[0] == before.genomes[0]
        assert after.genomes[-1].birth_operation == "MIGRATION_COPY"


def test_migrant_does_not_carry_weights() -> None:
    population = _population()
    counter = iter(range(100))
    migrated, _ = migrate_ring(
        population,
        {island.island_id: island.genomes[0].genome_id for island in population.islands},
        {island.island_id: island.genomes[-1].genome_id for island in population.islands},
        lambda prefix, generation: f"{prefix}-{generation}-{next(counter)}",
    )
    for island in migrated.islands:
        migrant = island.genomes[-1]
        assert migrant.birth_operation == "MIGRATION_COPY"
        assert not hasattr(migrant, "weights")
        assert not hasattr(migrant, "optimizer")
        assert not hasattr(migrant, "replay")


def test_receiver_elite_is_protected() -> None:
    population = _population()
    try:
        migrate_ring(
            population,
            {island.island_id: island.genomes[0].genome_id for island in population.islands},
            {island.island_id: island.genomes[0].genome_id for island in population.islands},
            lambda prefix, generation: f"{prefix}-{generation}",
        )
    except ValueError as error:
        assert "elite" in str(error)
    else:
        raise AssertionError("migration replaced an elite")
