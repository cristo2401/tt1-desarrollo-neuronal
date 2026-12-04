from __future__ import annotations

import pytest
import torch

from neurodev_phase5.tasks.partitions import Phase5TaskRegistry
from neurodev_phase5.tasks.structural_need_suite import StructuralNeed, StructuralNeedSuite


def test_structural_need_suite_is_deterministic_and_identity_blind() -> None:
    suite = StructuralNeedSuite(101)
    first = suite.sample(StructuralNeed.MIXED_UNLABELED, 8)
    second = suite.sample(StructuralNeed.MIXED_UNLABELED, 8)
    torch.testing.assert_close(first.observations, second.observations)
    assert torch.equal(first.targets, second.targets)
    assert not first.task_id_given_to_model
    assert len(set(first.need_for_analysis_only)) == 4


def test_phase5_meta_and_test_partitions_cannot_select() -> None:
    registry = Phase5TaskRegistry()
    with pytest.raises(ValueError, match="T_EVO_P5"):
        registry.for_selection("P5_STRUCTURAL_META")
    with pytest.raises(PermissionError, match="sealed"):
        registry.load_during_search("P5_STRUCTURAL_TEST")
