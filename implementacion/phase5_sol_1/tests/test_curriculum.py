from __future__ import annotations

import copy

import pytest
import torch

from neurodev_phase5sol1.arena import Capability, CapabilityDataset, DiscoverySplit
from neurodev_phase5sol1.curriculum import (
    DEFAULT_CURRICULUM,
    CheckpointableBatchStream,
    CurriculumState,
    ProbeConsumptionLedger,
    StageDataset,
)


def test_default_curriculum_revisits_a_and_advances_exactly() -> None:
    assert DEFAULT_CURRICULUM[0].capabilities == DEFAULT_CURRICULUM[-1].capabilities
    state = CurriculumState()
    total = sum(stage.updates for stage in DEFAULT_CURRICULUM)
    for _ in range(total):
        state.advance(DEFAULT_CURRICULUM)
    assert state.is_complete(DEFAULT_CURRICULUM)
    assert state.global_update == total
    with pytest.raises(StopIteration):
        state.advance(DEFAULT_CURRICULUM)


def test_stage_view_filters_without_exposing_metadata() -> None:
    source = CapabilityDataset(DiscoverySplit.TRAIN, pairs_per_capability=2)
    view = StageDataset(source, (Capability.LOCAL_1D, Capability.LOCAL_2D))
    assert len(view) == 8
    assert set(view[0]) == {"tokens", "valid", "coords", "layout", "target"}


def test_batch_stream_resume_is_bit_exact_mid_epoch() -> None:
    source = CapabilityDataset(DiscoverySplit.TRAIN, pairs_per_capability=2)
    view = StageDataset(source, (Capability.LOCAL_1D, Capability.LOCAL_2D))
    first = CheckpointableBatchStream(
        view, dataset_hash=view.dataset_hash, batch_size=3, seed=19
    )
    _ = first.next_batch()
    saved = copy.deepcopy(first.state_dict())
    expected = first.next_batch()

    second = CheckpointableBatchStream(
        view, dataset_hash=view.dataset_hash, batch_size=3, seed=999
    )
    second.load_state_dict(saved)
    actual = second.next_batch()
    assert all(torch.equal(expected[key], actual[key]) for key in expected)


def test_batch_stream_rejects_wrong_dataset() -> None:
    source = CapabilityDataset(DiscoverySplit.TRAIN, pairs_per_capability=1)
    first_view = StageDataset(source, (Capability.VALUE_COPY,))
    second_view = StageDataset(source, (Capability.LOCAL_1D,))
    first = CheckpointableBatchStream(
        first_view, dataset_hash=first_view.dataset_hash, batch_size=2, seed=1
    )
    second = CheckpointableBatchStream(
        second_view, dataset_hash=second_view.dataset_hash, batch_size=2, seed=1
    )
    with pytest.raises(ValueError, match="dataset hash"):
        second.load_state_dict(first.state_dict())


def test_probe_blocks_are_one_use_and_restorable() -> None:
    ledger = ProbeConsumptionLedger()
    ledger.consume("stage-a-window-0")
    with pytest.raises(ValueError, match="already consumed"):
        ledger.consume("stage-a-window-0")
    restored = ProbeConsumptionLedger()
    restored.load_state_dict(ledger.state_dict())
    with pytest.raises(ValueError, match="already consumed"):
        restored.consume("stage-a-window-0")

