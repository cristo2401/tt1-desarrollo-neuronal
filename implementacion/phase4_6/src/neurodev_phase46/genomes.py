"""Tratamientos genéticos heredados sin modificar Phase 4/4.5."""

from __future__ import annotations

from pathlib import Path

from neurodev_phase4.genome.representation import TypedGenome
from neurodev_phase45.genomes import SourceGenomes, load_source_genomes


def load_sources(campaigns: Path, seeds: list[int]) -> dict[int, SourceGenomes]:
    return {seed: load_source_genomes(campaigns, seed) for seed in seeds}


def structural_genome(source: SourceGenomes) -> TypedGenome:
    """Mejor tratamiento estructural observado: g_dev20 con g_learn neutral."""

    return source.dev_g20_learn_neutral


def learned_neutral_genome(source: SourceGenomes) -> TypedGenome:
    return source.neutral


def learned_g20_learning_genome(source: SourceGenomes) -> TypedGenome:
    return source.dev_neutral_learn_g20

