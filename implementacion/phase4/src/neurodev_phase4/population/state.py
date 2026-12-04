"""Estado serializable de 16 genotipos distribuidos en cuatro islas."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from neurodev_phase4.genome.representation import TypedGenome


@dataclass(frozen=True, slots=True)
class Island:
    island_id: str
    genomes: tuple[TypedGenome, ...]
    elite_genome_id: str | None = None

    def __post_init__(self) -> None:
        if len(self.genomes) != 4:
            raise ValueError("each Phase 4 island must contain four genomes")
        ids = {genome.genome_id for genome in self.genomes}
        if len(ids) != 4:
            raise ValueError("genome IDs must be unique inside an island")
        if self.elite_genome_id is not None and self.elite_genome_id not in ids:
            raise ValueError("island elite is not resident")

    def genome(self, genome_id: str) -> TypedGenome:
        for genome in self.genomes:
            if genome.genome_id == genome_id:
                return genome
        raise KeyError(genome_id)


@dataclass(frozen=True, slots=True)
class Population:
    population_id: str
    generation: int
    islands: tuple[Island, ...]

    def __post_init__(self) -> None:
        if len(self.islands) != 4:
            raise ValueError("Phase 4 requires four islands")
        if self.generation < 0:
            raise ValueError("population generation cannot be negative")
        genomes = self.genomes
        if len(genomes) != 16:
            raise ValueError("Phase 4 requires 16 genomes")
        if len({genome.genome_id for genome in genomes}) != 16:
            raise ValueError("population genome IDs must be globally unique")

    @property
    def genomes(self) -> tuple[TypedGenome, ...]:
        return tuple(genome for island in self.islands for genome in island.genomes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "population_id": self.population_id,
            "generation": self.generation,
            "islands": [
                {
                    "island_id": island.island_id,
                    "elite_genome_id": island.elite_genome_id,
                    "genomes": [genome.to_dict() for genome in island.genomes],
                }
                for island in self.islands
            ],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> Population:
        return cls(
            str(payload["population_id"]),
            int(payload["generation"]),
            tuple(
                Island(
                    str(item["island_id"]),
                    tuple(TypedGenome.from_dict(genome) for genome in item["genomes"]),
                    (
                        str(item["elite_genome_id"])
                        if item["elite_genome_id"] is not None
                        else None
                    ),
                )
                for item in payload["islands"]
            ),
        )
