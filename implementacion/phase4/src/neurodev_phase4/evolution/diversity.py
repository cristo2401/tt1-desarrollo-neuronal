"""Diversidad genotípica, fenotípica y efectiva de linajes."""

from __future__ import annotations

import math
from collections import Counter

from neurodev_phase4.evaluation.fitness import PhenotypeDescriptor
from neurodev_phase4.genome.representation import BLOCK_SLICES, GenomeBlock, TypedGenome


def genotype_diversity(
    genomes: tuple[TypedGenome, ...], block: GenomeBlock | None = None
) -> float:
    if len(genomes) < 2:
        return 0.0
    region = BLOCK_SLICES[block] if block is not None else slice(0, 64)
    dimensions = region.stop - region.start
    distances = [
        math.sqrt(
            sum(
                (left - right) ** 2
                for left, right in zip(
                    first.values[region], second.values[region], strict=True
                )
            )
        )
        / math.sqrt(dimensions)
        for index, first in enumerate(genomes)
        for second in genomes[index + 1 :]
    ]
    return sum(distances) / len(distances)


def phenotype_diversity(descriptors: tuple[PhenotypeDescriptor, ...]) -> float:
    if len(descriptors) < 2:
        return 0.0
    distances = [
        math.sqrt(
            sum(
                (left - right) ** 2
                for left, right in zip(first.vector(), second.vector(), strict=True)
            )
        )
        for index, first in enumerate(descriptors)
        for second in descriptors[index + 1 :]
    ]
    return sum(distances) / len(distances)


def effective_lineage_count(genomes: tuple[TypedGenome, ...]) -> float:
    if not genomes:
        return 0.0
    counts = Counter(genome.lineage_id for genome in genomes)
    total = len(genomes)
    return 1.0 / sum((count / total) ** 2 for count in counts.values())
