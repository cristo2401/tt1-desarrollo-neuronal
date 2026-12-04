from __future__ import annotations

from neurodev_phase4.genome.representation import BLOCK_SLICES, GenomeBlock, TypedGenome

from neurodev_phase45.genomes import _graft


def test_graft_separates_active_blocks() -> None:
    dev = TypedGenome("dev", "dev", 20, tuple(0.5 for _ in range(64)))
    learn = TypedGenome("learn", "learn", 20, tuple(-0.25 for _ in range(64)))
    graft = _graft("graft", 7, development=dev, learning=learn)
    assert (
        graft.values[BLOCK_SLICES[GenomeBlock.DEVELOPMENT]]
        == dev.values[BLOCK_SLICES[GenomeBlock.DEVELOPMENT]]
    )
    assert (
        graft.values[BLOCK_SLICES[GenomeBlock.LEARN]]
        == learn.values[BLOCK_SLICES[GenomeBlock.LEARN]]
    )
    assert set(graft.values[BLOCK_SLICES[GenomeBlock.MUTATION]]) == {0.0}
    assert set(graft.values[BLOCK_SLICES[GenomeBlock.RESOURCE]]) == {0.0}
