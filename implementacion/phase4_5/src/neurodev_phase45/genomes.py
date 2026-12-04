"""Carga preinscrita y grafts factoriales de los genomas congelados."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from neurodev_phase4.genome.representation import BLOCK_SLICES, GenomeBlock, TypedGenome

from neurodev_phase45.io import read_json


@dataclass(frozen=True, slots=True)
class SourceGenomes:
    seed: int
    g0: TypedGenome
    g20: TypedGenome
    neutral: TypedGenome
    dev_g20_learn_neutral: TypedGenome
    dev_neutral_learn_g20: TypedGenome
    random_g20: TypedGenome

    def for_condition(self, condition: str) -> TypedGenome:
        mapping = {
            "FULL_G20": self.g20,
            "FOUNDER_G0": self.g0,
            "NEUTRAL": self.neutral,
            "DEV_G20_LEARN_NEUTRAL": self.dev_g20_learn_neutral,
            "DEV_NEUTRAL_LEARN_G20": self.dev_neutral_learn_g20,
            "FULL_G20_NO_GROWTH": self.g20,
            "FULL_G20_STATIC_MATCHED": self.g20,
            "RANDOM_SEARCH_G20": self.random_g20,
        }
        try:
            return mapping[condition]
        except KeyError as error:
            raise ValueError(f"unknown Phase 4.5 condition {condition!r}") from error


def load_source_genomes(campaigns: Path, seed: int) -> SourceGenomes:
    joint = campaigns / f"EVOLVED_JOINT_seed{seed}"
    random = campaigns / f"RANDOM_GENOME_SEARCH_seed{seed}"
    g0 = _champion(joint / "generation_000.json")
    g20 = _champion(joint / "generation_020.json")
    random_g20 = _champion(random / "generation_020.json")
    neutral = TypedGenome(
        genome_id=f"p45-neutral-s{seed}",
        lineage_id=f"p45-neutral-s{seed}",
        generation=20,
        values=(0.0,) * 64,
        birth_operation="P45_NEUTRAL_CONTROL",
    )
    dev = _graft(
        f"p45-dev20-learn0-s{seed}",
        seed,
        development=g20,
        learning=neutral,
    )
    learn = _graft(
        f"p45-dev0-learn20-s{seed}",
        seed,
        development=neutral,
        learning=g20,
    )
    return SourceGenomes(seed, g0, g20, neutral, dev, learn, random_g20)


def _champion(path: Path) -> TypedGenome:
    generation = read_json(path)
    champion_id = str(generation["champion_genome_id"])
    population = generation["population"]
    if not isinstance(population, list):
        raise TypeError(f"{path}: population is not a list")
    raw = next(item for item in population if item["genome_id"] == champion_id)
    return TypedGenome.from_dict(raw)


def _graft(
    genome_id: str,
    seed: int,
    *,
    development: TypedGenome,
    learning: TypedGenome,
) -> TypedGenome:
    values = [0.0] * 64
    dev_slice = BLOCK_SLICES[GenomeBlock.DEVELOPMENT]
    learn_slice = BLOCK_SLICES[GenomeBlock.LEARN]
    values[dev_slice] = development.values[dev_slice]
    values[learn_slice] = learning.values[learn_slice]
    return TypedGenome(
        genome_id=genome_id,
        lineage_id=f"p45-graft-s{seed}",
        generation=20,
        values=tuple(values),
        parent_ids=(development.genome_id, learning.genome_id),
        birth_operation="P45_BLOCK_GRAFT",
    )
