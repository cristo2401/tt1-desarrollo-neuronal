from __future__ import annotations

import json

import torch

from neurodev_phase5sol1.arena import (
    DIMENSION,
    TOKENS,
    ArenaLayout,
    Capability,
    CapabilityArena,
    CapabilityDataset,
    DiscoverySplit,
)


def test_arena_is_deterministic_balanced_and_json_safe() -> None:
    first = CapabilityArena(generation_seed=91, pairs_per_capability=3)
    second = CapabilityArena(generation_seed=91, pairs_per_capability=3)
    assert first.audit()["status"] == "PASS"
    assert first.dataset(DiscoverySplit.TRAIN).dataset_hash == second.dataset(
        DiscoverySplit.TRAIN
    ).dataset_hash
    json.dumps(first.audit(), allow_nan=False)


def test_visible_item_never_contains_capability_or_pair_metadata() -> None:
    dataset = CapabilityDataset(DiscoverySplit.TRAIN, pairs_per_capability=1)
    item = dataset[0]
    assert set(item) == {"tokens", "valid", "coords", "layout", "target"}
    assert item["tokens"].shape == (TOKENS, DIMENSION)
    assert item["valid"].dtype is torch.bool
    assert dataset.metadata(0).capability is Capability.VALUE_COPY
    assert dataset.metadata(0).confirmatory is False


def test_each_capability_is_exactly_balanced() -> None:
    dataset = CapabilityDataset(DiscoverySplit.INNER_PROBE, pairs_per_capability=5)
    for capability in Capability:
        targets = [
            int(dataset[index]["target"].item())
            for index in range(len(dataset))
            if dataset.metadata(index).capability is capability
        ]
        assert targets.count(0) == 5
        assert targets.count(1) == 5


def test_layouts_are_explicit_not_dataset_names() -> None:
    dataset = CapabilityDataset(DiscoverySplit.TRAIN, pairs_per_capability=1)
    seen = {ArenaLayout(int(dataset[index]["layout"].item())) for index in range(len(dataset))}
    assert seen == set(ArenaLayout)


def test_getitem_returns_clones() -> None:
    dataset = CapabilityDataset(DiscoverySplit.TRAIN, pairs_per_capability=1)
    item = dataset[0]
    item["tokens"].fill_(999.0)
    assert not torch.equal(item["tokens"], dataset[0]["tokens"])


def test_splits_have_distinct_hashes() -> None:
    arena = CapabilityArena(generation_seed=22, pairs_per_capability=1)
    hashes = {arena.dataset(split).dataset_hash for split in DiscoverySplit}
    assert len(hashes) == len(DiscoverySplit)

