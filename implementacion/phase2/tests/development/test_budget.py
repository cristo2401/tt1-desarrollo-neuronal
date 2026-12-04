from __future__ import annotations

import torch
from conftest import mlp_state

from neurodev_phase2.development.actions import RollbackReason, StructuralAction
from neurodev_phase2.development.engine import StructuralEngine, StructuralSafetyKernel
from neurodev_phase2.development.proposals import MutationProposal


def test_budget_rejects_before_allocation() -> None:
    state = mlp_state()
    current_parameters = sum(parameter.numel() for parameter in state.model.parameters())
    engine = StructuralEngine(state, StructuralSafetyKernel(hard_parameter_cap=current_parameters))
    proposal = MutationProposal("too-large", StructuralAction.WIDEN, "hidden", new_size=12)
    result = engine.mutate(proposal, torch.randn(4, 16, dtype=torch.float64))
    assert result.reason is RollbackReason.BUDGET_EXCEEDED
    assert engine.candidate_build_count == 0
    assert engine.state is state
