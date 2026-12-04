from __future__ import annotations

import torch

from neurodev_phase5sol1.arena import DiscoverySplit
from neurodev_phase5sol1.episodic_arena import EpisodicMemoryDataset


def test_episodic_arena_is_deterministic_paired_and_private() -> None:
    first = EpisodicMemoryDataset(DiscoverySplit.TRAIN, generation_seed=17, pairs=3)
    second = EpisodicMemoryDataset(DiscoverySplit.TRAIN, generation_seed=17, pairs=3)
    assert first.dataset_hash == second.dataset_hash
    assert first.audit_integrity()["status"] == "PASS"
    sample = first[0]
    assert "pair_index" not in sample
    assert "generation_seed" not in sample
    assert torch.equal(first[0]["query_tokens"], first[1]["query_tokens"])
    assert not torch.equal(first[0]["context_tokens"], first[1]["context_tokens"])
    assert int(first[0]["target"]) != int(first[1]["target"])


def test_episodic_splits_are_disjoint() -> None:
    hashes = {
        EpisodicMemoryDataset(split, generation_seed=19, pairs=2).dataset_hash
        for split in DiscoverySplit
    }
    assert len(hashes) == len(DiscoverySplit)


def test_dataset_returns_defensive_tensor_copies() -> None:
    dataset = EpisodicMemoryDataset(DiscoverySplit.INNER_PROBE, pairs=1)
    sample = dataset[0]
    sample["context_tokens"].zero_()
    assert bool(torch.count_nonzero(dataset[0]["context_tokens"]))
