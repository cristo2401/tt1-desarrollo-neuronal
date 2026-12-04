from __future__ import annotations

import pytest

from neurodev_phase4.genome.representation import (
    ACTIVE_PHASE4_BLOCKS,
    GenomeBlock,
    TypedGenome,
    zero_founder,
)


def test_typed_genome_has_frozen_dimension_and_blocks() -> None:
    genome = zero_founder("g0", "lineage-0")
    assert len(genome.values) == 64
    assert len(genome.block(GenomeBlock.DEVELOPMENT)) == 24
    assert len(genome.block(GenomeBlock.LEARN)) == 20
    assert len(genome.block(GenomeBlock.MUTATION)) == 8
    assert len(genome.block(GenomeBlock.RESOURCE)) == 12
    assert ACTIVE_PHASE4_BLOCKS == (GenomeBlock.DEVELOPMENT, GenomeBlock.LEARN)


def test_genome_hash_depends_only_on_heritable_schema_and_values() -> None:
    first = zero_founder("g0", "lineage-0")
    second = zero_founder("different-id", "different-lineage")
    assert first.genome_hash == second.genome_hash


def test_genome_rejects_wrong_dimension_nonfinite_and_unbounded_values() -> None:
    with pytest.raises(ValueError, match="64"):
        TypedGenome("g", "l", 0, (0.0,) * 63)
    with pytest.raises(ValueError, match="non-finite"):
        TypedGenome("g", "l", 0, (float("nan"),) + (0.0,) * 63)
    with pytest.raises(ValueError, match="bounds"):
        TypedGenome("g", "l", 0, (4.0,) + (0.0,) * 63)


def test_genome_roundtrip_checks_hash() -> None:
    genome = zero_founder("g0", "lineage-0")
    assert TypedGenome.from_dict(genome.to_dict()) == genome
    corrupted = genome.to_dict()
    corrupted["genome_hash"] = "bad"
    with pytest.raises(ValueError, match="hash"):
        TypedGenome.from_dict(corrupted)
