from __future__ import annotations

import random

from neurodev_phase4.genome.operators import gaussian_mutation
from neurodev_phase4.genome.representation import GenomeBlock, TypedGenome, zero_founder


def test_mutation_is_reproducible() -> None:
    parent = zero_founder("parent", "lineage")
    first, first_report = gaussian_mutation(
        parent, child_id="child", generation=1, rng=random.Random(7)
    )
    second, second_report = gaussian_mutation(
        parent, child_id="child", generation=1, rng=random.Random(7)
    )
    assert first == second
    assert first_report == second_report


def test_mutation_does_not_modify_parent() -> None:
    parent = zero_founder("parent", "lineage")
    before = parent.values
    child, report = gaussian_mutation(
        parent, child_id="child", generation=1, rng=random.Random(8)
    )
    assert parent.values == before
    assert child.values[44:] == parent.values[44:]
    assert child.values[:44] != parent.values[:44]
    assert report.changed_blocks == (GenomeBlock.DEVELOPMENT, GenomeBlock.LEARN)


def test_mutation_respects_clip() -> None:
    parent = TypedGenome("parent", "lineage", 0, (3.0,) * 64)
    child, report = gaussian_mutation(
        parent, child_id="child", generation=1, rng=random.Random(2), sigma=10.0
    )
    assert all(-3.0 <= value <= 3.0 for value in child.values)
    assert report.clipped_values > 0


def test_block_mask_always_changes_at_least_one_named_gene() -> None:
    parent = zero_founder("parent", "lineage")
    child, report = gaussian_mutation(
        parent,
        child_id="child",
        generation=1,
        rng=random.Random(3),
        blocks=(GenomeBlock.DEVELOPMENT,),
        gene_mask_rate=1e-9,
    )
    assert child.genome_hash != parent.genome_hash
    assert report.mutated_gene_ids
    assert report.changed_blocks == (GenomeBlock.DEVELOPMENT,)
