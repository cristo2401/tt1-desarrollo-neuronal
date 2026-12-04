from __future__ import annotations

import pytest
import torch

from neurodev_galaxy2.arena import (
    ArenaSplit,
    Mechanism,
    MechanisticDataset,
    _episodic_target,
)
from neurodev_galaxy2.promotion import PromotionCandidate, select_long, select_medium


def test_all_mechanistic_arenas_are_balanced_and_deterministic() -> None:
    for mechanism in Mechanism:
        first = MechanisticDataset(mechanism, ArenaSplit.SEARCH_TRAIN, seed=41, examples=32)
        second = MechanisticDataset(mechanism, ArenaSplit.SEARCH_TRAIN, seed=41, examples=32)
        assert first.sha256 == second.sha256
        tokens, targets, resets = first.tensors()
        assert tokens.shape == (32, 8, 48)
        assert int(targets.sum()) == 16
        assert resets.dtype == torch.bool
        assert first.manifest()["program_inputs_contain_task_id"] is False
        if mechanism.episodic:
            assert bool(resets[::2].all())
            assert not bool(resets[1::2].any())


def test_second_episodic_label_depends_on_previous_call() -> None:
    first = torch.zeros((8, 48))
    second = torch.zeros((8, 48))
    without_cue = _episodic_target(
        Mechanism.SET_EPISODIC, first, second, second_call=True
    )
    first[:, 0] = 2.0
    with_cue = _episodic_target(
        Mechanism.SET_EPISODIC, first, second, second_call=True
    )
    assert without_cue == 0
    assert with_cue == 1


@pytest.mark.parametrize(
    "mechanism",
    (Mechanism.SET_COPY, Mechanism.SET_BINDING, Mechanism.SET_COMPOSITION),
)
def test_set_labels_are_permutation_invariant(mechanism: Mechanism) -> None:
    first = MechanisticDataset(mechanism, ArenaSplit.SEARCH_TRAIN, seed=91, examples=32)
    tokens, targets, _ = first.tensors()
    permutation = torch.tensor([6, 1, 7, 0, 4, 2, 5, 3])
    from neurodev_galaxy2.arena import _target

    observed = torch.tensor([_target(mechanism, item[permutation]) for item in tokens])
    assert torch.equal(observed, targets)


def test_promotions_include_rejected_audits_with_exact_propensity() -> None:
    candidates = [
        PromotionCandidate(f"{index:064x}", float(index), (index % 8, (index // 8) % 8))
        for index in range(20)
    ]
    medium = select_medium(candidates, global_top=4, niche_top=4, audit_count=4, seed=7)
    assert len(medium) == 12
    audits = [item for item in medium if not item.reproduction_eligible]
    assert len(audits) == 4
    assert audits[0].propensity == pytest.approx(4 / 12)
    long = select_long(
        [item for item in candidates[:12]],
        top_count=2,
        audit_count=2,
        seed=8,
    )
    assert len(long) == 4
    assert sum(not item.reproduction_eligible for item in long) == 2
