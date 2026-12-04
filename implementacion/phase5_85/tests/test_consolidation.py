from __future__ import annotations

import torch
from neurodev_phase58.genome import GenomeKind, GenomeSpec, HeritableGenome

from neurodev_phase585.consolidation import ConsolidationKind, GeneticConsolidator


def test_all_consolidators_are_finite() -> None:
    for kind in ConsolidationKind:
        genome = HeritableGenome(GenomeSpec(GenomeKind.ATTENTION_RESIDUAL, rank=4, slots=4))
        consolidator = GeneticConsolidator(kind, genome)
        penalty = consolidator.penalty(genome)
        assert torch.isfinite(penalty)


def test_homeostasis_scales_genetic_gradients() -> None:
    genome = HeritableGenome(GenomeSpec(GenomeKind.ATTENTION_RESIDUAL, rank=4, slots=4))
    output = genome(torch.randn(8, 24, 16)).logits.sum()
    output.backward()
    consolidator = GeneticConsolidator(ConsolidationKind.HOMEOSTATIC_SLOT, genome)
    before = [parameter.grad.clone() for parameter in genome.parameters() if parameter.grad is not None]
    consolidator.transform_gradients(genome)
    after = [parameter.grad for parameter in genome.parameters() if parameter.grad is not None]
    assert all(torch.linalg.vector_norm(right) <= torch.linalg.vector_norm(left) for left, right in zip(before, after, strict=True))
