"""Mutación gaussiana por bloques; Phase 4 prohíbe crossover."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass

from neurodev_phase4.genome.representation import (
    ACTIVE_PHASE4_BLOCKS,
    BLOCK_SLICES,
    FROZEN_GENOME_SPEC,
    GenomeBlock,
    TypedGenome,
)
from neurodev_phase4.genome.schema import FROZEN_SCHEMA


@dataclass(frozen=True, slots=True)
class MutationReport:
    parent_id: str
    child_id: str
    sigma: float
    changed_blocks: tuple[GenomeBlock, ...]
    mutated_gene_ids: tuple[str, ...]
    noise_vector_hash: str
    clipped_values: int


def gaussian_mutation(
    parent: TypedGenome,
    *,
    child_id: str,
    generation: int,
    rng: random.Random,
    sigma: float = 0.10,
    blocks: tuple[GenomeBlock, ...] = ACTIVE_PHASE4_BLOCKS,
    gene_mask_rate: float = 1.0,
) -> tuple[TypedGenome, MutationReport]:
    if sigma <= 0:
        raise ValueError("mutation sigma must be positive")
    if generation <= parent.generation:
        raise ValueError("child generation must follow parent generation")
    if not blocks:
        raise ValueError("mutation must enable at least one block")
    if not 0 < gene_mask_rate <= 1:
        raise ValueError("gene mask rate must be in (0, 1]")
    values = list(parent.values)
    noise = [0.0] * len(values)
    clipped = 0
    mutated_indices: list[int] = []
    for block in blocks:
        region = BLOCK_SLICES[block]
        for index in range(region.start, region.stop):
            if rng.random() > gene_mask_rate:
                continue
            perturbation = rng.gauss(0.0, sigma)
            raw = values[index] + perturbation
            bounded = min(
                FROZEN_GENOME_SPEC.upper_bound,
                max(FROZEN_GENOME_SPEC.lower_bound, raw),
            )
            clipped += int(raw != bounded)
            values[index] = bounded
            noise[index] = perturbation
            mutated_indices.append(index)
    if not mutated_indices:
        block = blocks[rng.randrange(len(blocks))]
        region = BLOCK_SLICES[block]
        index = rng.randrange(region.start, region.stop)
        perturbation = sigma if values[index] <= 0 else -sigma
        values[index] = min(3.0, max(-3.0, values[index] + perturbation))
        noise[index] = perturbation
        mutated_indices.append(index)
    if tuple(values) == parent.values:
        raise RuntimeError("mutation must change at least one gene")
    child = TypedGenome(
        genome_id=child_id,
        lineage_id=parent.lineage_id,
        generation=generation,
        values=tuple(values),
        parent_ids=(parent.genome_id,),
        birth_operation="GAUSSIAN_MUTATION",
    )
    changed_blocks = tuple(
        block
        for block in blocks
        if any(
            index in range(BLOCK_SLICES[block].start, BLOCK_SLICES[block].stop)
            for index in mutated_indices
        )
    )
    mutated_names = tuple(FROZEN_SCHEMA.genes[index].gene_id for index in mutated_indices)
    noise_hash = hashlib.sha256(
        json.dumps(noise, separators=(",", ":")).encode()
    ).hexdigest()
    return child, MutationReport(
        parent.genome_id,
        child_id,
        sigma,
        changed_blocks,
        mutated_names,
        noise_hash,
        clipped,
    )


def initial_perturbation(
    neutral: TypedGenome,
    *,
    child_id: str,
    rng: random.Random,
    sigma: float = 0.10,
    blocks: tuple[GenomeBlock, ...] = ACTIVE_PHASE4_BLOCKS,
) -> tuple[TypedGenome, MutationReport]:
    if neutral.generation != 0 or neutral.parent_ids:
        raise ValueError("initial perturbation requires a generation-zero founder")
    values = list(neutral.values)
    noise = [0.0] * len(values)
    mutated_indices: list[int] = []
    clipped = 0
    if not blocks:
        raise ValueError("initial perturbation requires at least one active block")
    for block in blocks:
        region = BLOCK_SLICES[block]
        for index in range(region.start, region.stop):
            perturbation = rng.gauss(0.0, sigma)
            raw = values[index] + perturbation
            bounded = min(3.0, max(-3.0, raw))
            values[index] = bounded
            noise[index] = perturbation
            clipped += int(raw != bounded)
            mutated_indices.append(index)
    child = TypedGenome(
        genome_id=child_id,
        lineage_id=neutral.lineage_id,
        generation=0,
        values=tuple(values),
        parent_ids=(neutral.genome_id,),
        birth_operation="INITIAL_PERTURBATION",
    )
    return child, MutationReport(
        neutral.genome_id,
        child.genome_id,
        sigma,
        blocks,
        tuple(FROZEN_SCHEMA.genes[index].gene_id for index in mutated_indices),
        hashlib.sha256(json.dumps(noise, separators=(",", ":")).encode()).hexdigest(),
        clipped,
    )
