from __future__ import annotations

import torch

from neurodev_phase2.development.actions import PruneKind, StructuralAction
from neurodev_phase2.development.engine import StructuralEngine
from neurodev_phase2.development.identity import initial_snapshot
from neurodev_phase2.development.proposals import MutationProposal
from neurodev_phase2.development.transaction import OrganismState
from neurodev_phase2.models.dynamic_mlp import DynamicMLP


def test_dormant_residual_block_can_be_removed_exactly() -> None:
    torch.manual_seed(91)
    model = DynamicMLP(4, 8, 2).double()
    engine = StructuralEngine(
        OrganismState(
            model,
            torch.optim.AdamW(model.parameters()),
            initial_snapshot(model, ("hidden",)),
        )
    )
    shadow = torch.randn(7, 4, dtype=torch.float64)
    added = engine.mutate(MutationProposal("add-before-remove", StructuralAction.ADD_BLOCK), shadow)
    assert added.committed
    with torch.no_grad():
        engine.state.model.blocks[0].output_projection.weight.normal_()
        engine.state.model.blocks[0].set_active(False)
        before = engine.state.model(shadow)
    removed_parameters = {id(parameter) for parameter in engine.state.model.blocks[0].parameters()}
    removed = engine.mutate(
        MutationProposal(
            "remove-dormant", StructuralAction.PRUNE, "blocks.0", prune_kind=PruneKind.PHYSICAL
        ),
        shadow,
    )
    assert removed.committed
    assert len(engine.state.model.blocks) == 0
    assert torch.equal(before, engine.state.model(shadow))
    optimizer_ids = {
        id(parameter)
        for group in engine.state.optimizer.param_groups
        for parameter in group["params"]
    }
    assert removed_parameters.isdisjoint(optimizer_ids)


def test_active_residual_block_cannot_be_removed() -> None:
    model = DynamicMLP(4, 8, 2).double()
    engine = StructuralEngine(
        OrganismState(
            model,
            torch.optim.AdamW(model.parameters()),
            initial_snapshot(model, ("hidden",)),
        )
    )
    shadow = torch.randn(3, 4, dtype=torch.float64)
    assert engine.mutate(
        MutationProposal("add-active", StructuralAction.ADD_BLOCK), shadow
    ).committed
    result = engine.mutate(
        MutationProposal(
            "remove-active", StructuralAction.PRUNE, "blocks.0", prune_kind=PruneKind.PHYSICAL
        ),
        shadow,
    )
    assert not result.committed
