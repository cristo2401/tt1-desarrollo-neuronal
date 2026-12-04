"""Mutación v2 con escalas separadas; crossover continúa ausente."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass

from neurodev_phase5.genome.representation import GenomeV2


@dataclass(frozen=True, slots=True)
class MutationV2Report:
    parent_id: str
    child_id: str
    sigma_old: float
    sigma_new: float
    old_genes_changed: int
    new_genes_changed: int
    noise_hash: str
    clip_count: int


def mutate_genome_v2(
    parent: GenomeV2,
    child_id: str,
    generation: int,
    rng: random.Random,
    *,
    sigma_old: float = 0.03,
    sigma_new: float = 0.12,
) -> tuple[GenomeV2, MutationV2Report]:
    if generation <= parent.generation or min(sigma_old, sigma_new) <= 0:
        raise ValueError("invalid generation or mutation sigma")
    values = list(parent.values)
    noise: list[float] = []
    clipped = 0
    for index in range(80):
        sigma = sigma_old if index < 64 else sigma_new
        perturbation = rng.gauss(0.0, sigma)
        unbounded = values[index] + perturbation
        bounded = min(3.0, max(-3.0, unbounded))
        clipped += int(unbounded != bounded)
        values[index] = bounded
        noise.append(perturbation)
    child = GenomeV2(
        child_id,
        parent.lineage_id,
        generation,
        tuple(values),
        (parent.genome_id,),
        "P5_BLOCK_AWARE_GAUSSIAN_MUTATION",
    )
    report = MutationV2Report(
        parent.genome_id,
        child_id,
        sigma_old,
        sigma_new,
        sum(
            left != right
            for left, right in zip(parent.values[:64], child.values[:64], strict=True)
        ),
        sum(
            left != right
            for left, right in zip(parent.values[64:], child.values[64:], strict=True)
        ),
        hashlib.sha256(json.dumps(noise, separators=(",", ":")).encode()).hexdigest(),
        clipped,
    )
    return child, report
