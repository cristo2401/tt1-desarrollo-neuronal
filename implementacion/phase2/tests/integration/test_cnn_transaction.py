from __future__ import annotations

import torch

from neurodev_phase2.development.actions import PruneKind, StructuralAction
from neurodev_phase2.development.engine import StructuralEngine
from neurodev_phase2.development.identity import initial_snapshot
from neurodev_phase2.development.proposals import MutationProposal
from neurodev_phase2.development.transaction import OrganismState
from neurodev_phase2.models.small_cnn import SmallCNN


def test_cnn_widen_and_exact_prune_are_transactional() -> None:
    torch.manual_seed(17)
    model = SmallCNN(4, 7, 3).double()
    optimizer = torch.optim.AdamW(model.parameters())
    engine = StructuralEngine(OrganismState(model, optimizer, initial_snapshot(model, ("conv1",))))
    observations = torch.randn(5, 1, 12, 12, dtype=torch.float64)
    widened = engine.mutate(
        MutationProposal("cnn-widen", StructuralAction.WIDEN, "conv1", new_size=7),
        observations,
    )
    assert widened.committed
    pruned = engine.mutate(
        MutationProposal(
            "cnn-prune",
            StructuralAction.PRUNE,
            "conv1",
            prune_kind=PruneKind.EXACT_MERGE,
        ),
        observations,
    )
    assert pruned.committed
    assert engine.state.architecture.architecture_version == 2
    assert engine.state.model.conv1.out_channels == 4  # type: ignore[attr-defined]
