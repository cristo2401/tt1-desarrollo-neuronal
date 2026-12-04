from __future__ import annotations

from pathlib import Path

import torch
from conftest import make_snapshot, registry_with_module

from neurodev_phase3.controllers.development_heuristic import HeuristicDevelopmentController
from neurodev_phase3.homeostasis.manager import HomeostasisManager
from neurodev_phase3.memory.replay_buffer import ReplayBuffer
from neurodev_phase3.organism.lifetime import (
    LifetimeOrchestrator,
    LifetimeState,
    load_lifetime_checkpoint,
    save_lifetime_checkpoint,
)
from neurodev_phase3.regulation.adaptive_rules import AdaptiveRuleRegulator


def _state() -> LifetimeState:
    replay = ReplayBuffer(capacity=10, seed=6)
    replay.add_batch(torch.arange(12).reshape(6, 2).float(), torch.arange(6) % 2)
    return LifetimeState(
        lifecycle=registry_with_module(),
        homeostasis=HomeostasisManager(),
        controller=HeuristicDevelopmentController(),
        regulator=AdaptiveRuleRegulator(),
        replay=replay,
    )


def _roundtrip(tmp_path: Path) -> tuple[LifetimeState, LifetimeState]:
    state = _state()
    snapshot = make_snapshot(step=1000, forgetting=0.7)
    LifetimeOrchestrator(state).diagnostic_cycle(snapshot)
    path = tmp_path / "lifetime.pt"
    save_lifetime_checkpoint(path, state)
    restored = load_lifetime_checkpoint(path)
    return state, restored


def test_checkpoint_preserves_lifecycle(tmp_path: Path) -> None:
    state, restored = _roundtrip(tmp_path)
    assert restored.lifecycle.state_dict() == state.lifecycle.state_dict()


def test_checkpoint_preserves_diagnostics(tmp_path: Path) -> None:
    state, restored = _roundtrip(tmp_path)
    assert restored.latest_diagnostics == state.latest_diagnostics


def test_checkpoint_preserves_regulator_state(tmp_path: Path) -> None:
    state, restored = _roundtrip(tmp_path)
    assert restored.regulator.state_dict() == state.regulator.state_dict()
    assert restored.homeostasis.persistence.counts == state.homeostasis.persistence.counts


def test_checkpoint_preserves_replay(tmp_path: Path) -> None:
    state, restored = _roundtrip(tmp_path)
    assert len(restored.replay.items) == len(state.replay.items)


def test_resume_reproduces_next_structural_decision(tmp_path: Path) -> None:
    state = _state()
    first_snapshot = make_snapshot(step=1000)
    LifetimeOrchestrator(state).diagnostic_cycle(first_snapshot)
    path = tmp_path / "resume.pt"
    save_lifetime_checkpoint(path, state)
    restored = load_lifetime_checkpoint(path)
    next_snapshot = make_snapshot(step=1500)
    original_decision, original_controls = LifetimeOrchestrator(state).diagnostic_cycle(
        next_snapshot
    )
    resumed_decision, resumed_controls = LifetimeOrchestrator(restored).diagnostic_cycle(
        next_snapshot
    )
    assert resumed_decision == original_decision
    assert resumed_controls == original_controls
    original_x, original_y = state.replay.sample(3)
    resumed_x, resumed_y = restored.replay.sample(3)
    assert torch.equal(original_x, resumed_x)
    assert torch.equal(original_y, resumed_y)
