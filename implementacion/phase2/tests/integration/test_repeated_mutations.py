from __future__ import annotations

import gc
import weakref

import torch
from conftest import mlp_state

from neurodev_phase2.development.actions import PruneKind, StructuralAction
from neurodev_phase2.development.engine import StructuralEngine
from neurodev_phase2.development.proposals import MutationProposal
from neurodev_phase2.morphisms.optimizer_transfer import assert_optimizer_coverage


def test_repeated_mutations_do_not_retain_old_models() -> None:
    engine = StructuralEngine(mlp_state())
    shadow = torch.randn(4, 16, dtype=torch.float64)
    old_refs: list[weakref.ReferenceType[torch.nn.Module]] = []
    for cycle in range(3):
        old_refs.append(weakref.ref(engine.state.model))
        widened = engine.mutate(
            MutationProposal(f"widen-{cycle}", StructuralAction.WIDEN, "hidden", new_size=12),
            shadow,
        )
        assert widened.committed
        pruned = engine.mutate(
            MutationProposal(
                f"prune-{cycle}",
                StructuralAction.PRUNE,
                "hidden",
                prune_kind=PruneKind.EXACT_MERGE,
            ),
            shadow,
        )
        assert pruned.committed
        assert "hidden" not in engine.state.widen_records
        assert_optimizer_coverage(engine.state.optimizer, engine.state.model)
    gc.collect()
    assert all(reference() is None for reference in old_refs)
