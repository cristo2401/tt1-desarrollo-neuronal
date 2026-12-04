from __future__ import annotations

import torch
from conftest import mlp_state
from pytest import MonkeyPatch

from neurodev_phase2.development.actions import (
    PruneKind,
    StructuralAction,
    TransactionState,
)
from neurodev_phase2.development.engine import StructuralEngine
from neurodev_phase2.development.events import InMemoryStructuralEvents, StructuralEventType
from neurodev_phase2.development.proposals import MutationProposal
from neurodev_phase2.development.transaction import MutationExecutionContext


def test_noop_preserves_everything() -> None:
    state = mlp_state()
    events = InMemoryStructuralEvents()
    engine = StructuralEngine(state, events=events)
    result = engine.mutate(
        MutationProposal("noop", StructuralAction.NOOP),
        torch.randn(4, 16, dtype=torch.float64),
    )
    assert result.committed
    assert engine.state is state
    assert result.architecture_hash_before == result.architecture_hash_after


def test_widen_transaction_commits_one_version_and_events() -> None:
    state = mlp_state()
    events = InMemoryStructuralEvents()
    engine = StructuralEngine(state, events=events)
    result = engine.mutate(
        MutationProposal("w1", StructuralAction.WIDEN, "hidden", new_size=12),
        torch.randn(6, 16, dtype=torch.float64),
    )
    assert result.state is TransactionState.COMMITTED
    assert engine.state.architecture.architecture_version == 1
    event_types = [event.event_type for event in events.events]
    assert event_types == [
        StructuralEventType.STRUCTURE_PROPOSED,
        StructuralEventType.CANDIDATE_BUILT,
        StructuralEventType.PARAMETERS_MAPPED,
        StructuralEventType.OPTIMIZER_MIGRATED,
        StructuralEventType.SHADOW_VALIDATION_STARTED,
        StructuralEventType.SHADOW_VALIDATION_PASSED,
        StructuralEventType.STRUCTURE_COMMITTED,
    ]


def test_bad_prune_rolls_back_active_model_and_optimizer() -> None:
    state = mlp_state()
    engine = StructuralEngine(state)
    model_before = state.model
    optimizer_before = state.optimizer
    tensors_before = {name: tensor.clone() for name, tensor in state.model.state_dict().items()}
    proposal = MutationProposal(
        "bad-prune",
        StructuralAction.PRUNE,
        "hidden",
        indices=(0, 1, 2, 3, 4, 5),
        prune_kind=PruneKind.APPROXIMATE,
    )
    result = engine.mutate(proposal, torch.randn(20, 16, dtype=torch.float64))
    assert result.state is TransactionState.ROLLED_BACK
    assert engine.state.model is model_before
    assert engine.state.optimizer is optimizer_before
    assert all(
        torch.equal(tensors_before[name], tensor)
        for name, tensor in engine.state.model.state_dict().items()
    )


def test_add_block_commits_without_output_discontinuity() -> None:
    state = mlp_state()
    engine = StructuralEngine(state)
    result = engine.mutate(
        MutationProposal("add", StructuralAction.ADD_BLOCK),
        torch.randn(8, 16, dtype=torch.float64),
    )
    assert result.committed
    assert result.shadow_report is not None
    assert result.shadow_report.max_abs_logit_delta == 0


def test_transaction_preserves_auxiliary_state_and_counters() -> None:
    state = mlp_state()
    state.scheduler_state = {"last_epoch": 17}
    state.amp_scaler_state = {"scale": 65536.0}
    state.trainer_counters = {"epoch": 3, "samples": 1200}
    engine = StructuralEngine(state)
    result = engine.mutate(
        MutationProposal("aux", StructuralAction.WIDEN, "hidden", new_size=10),
        torch.randn(4, 16, dtype=torch.float64),
    )
    assert result.committed
    assert engine.state.global_step == 7
    assert engine.state.scheduler_state == {"last_epoch": 17}
    assert engine.state.amp_scaler_state == {"scale": 65536.0}
    assert engine.state.trainer_counters == {"epoch": 3, "samples": 1200}


def test_unsafe_step_boundary_is_rejected_before_allocation() -> None:
    state = mlp_state()
    engine = StructuralEngine(state)
    result = engine.mutate(
        MutationProposal("unsafe", StructuralAction.WIDEN, "hidden", new_size=10),
        torch.randn(4, 16, dtype=torch.float64),
        context=MutationExecutionContext(forward_in_progress=True),
    )
    assert result.state is TransactionState.REJECTED
    assert engine.candidate_build_count == 0
    assert engine.state is state


def test_missing_temporary_checkpoint_is_rejected() -> None:
    state = mlp_state()
    engine = StructuralEngine(state)
    result = engine.mutate(
        MutationProposal("no-checkpoint", StructuralAction.ADD_BLOCK),
        torch.randn(4, 16, dtype=torch.float64),
        context=MutationExecutionContext(checkpoint_available=False),
    )
    assert result.state is TransactionState.REJECTED
    assert result.reason is not None and result.reason.value == "CHECKPOINT_FAILURE"


def test_candidate_build_failure_returns_a_valid_rollback(monkeypatch: MonkeyPatch) -> None:
    state = mlp_state()
    engine = StructuralEngine(state)

    def fail_build(_proposal: MutationProposal) -> None:
        raise ValueError("synthetic build failure")

    monkeypatch.setattr(engine, "_build_candidate", fail_build)
    result = engine.mutate(
        MutationProposal("broken", StructuralAction.WIDEN, "hidden", new_size=10),
        torch.randn(4, 16, dtype=torch.float64),
    )
    assert result.state is TransactionState.ROLLED_BACK
    assert result.committed is False
    assert result.reason is not None and result.reason.value == "UNKNOWN_ERROR"
    assert engine.state is state
