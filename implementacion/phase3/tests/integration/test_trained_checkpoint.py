from __future__ import annotations

from pathlib import Path

import torch
from neurodev_phase2.development.actions import StructuralAction
from neurodev_phase2.development.engine import StructuralEngine
from neurodev_phase2.development.identity import initial_snapshot
from neurodev_phase2.development.proposals import MutationProposal
from neurodev_phase2.development.transaction import OrganismState
from neurodev_phase2.models.dynamic_mlp import DynamicMLP

from neurodev_phase3.controllers.development_heuristic import HeuristicDevelopmentController
from neurodev_phase3.experiments.lifetime_runner import (
    _save_training_checkpoint,
    restore_training_checkpoint,
)
from neurodev_phase3.homeostasis.constraints import HomeostasisConstraints
from neurodev_phase3.homeostasis.manager import HomeostasisManager
from neurodev_phase3.memory.replay_buffer import ReplayBuffer
from neurodev_phase3.organism.lifecycle import LifecycleRegistry
from neurodev_phase3.organism.lifetime import LifetimeState
from neurodev_phase3.regulation.adaptive_rules import AdaptiveRuleRegulator


def test_trained_checkpoint_reconstructs_dynamic_anatomy(tmp_path: Path) -> None:
    torch.manual_seed(83)
    model = DynamicMLP(2, 4, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    x = torch.randn(12, 2)
    y = torch.randint(0, 2, (12,))
    loss = torch.nn.functional.cross_entropy(model(x), y)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    engine = StructuralEngine(OrganismState(model, optimizer, initial_snapshot(model, ("hidden",))))
    assert engine.mutate(
        MutationProposal("checkpoint-block", StructuralAction.ADD_BLOCK), x, y
    ).committed
    engine.state.model.blocks[0].set_active(False)
    engine.state.global_step = 500
    lifecycle = LifecycleRegistry()
    lifecycle.birth(
        module_id="base-hidden",
        module_type="ProtectedBaseCohort",
        parent_module_ids=(),
        birth_mutation_id="initial",
        birth_step=0,
        unit_ids=(),
        parameter_ids=(),
        protected=True,
        runtime_path="hidden",
        cohort_indices=(0, 1, 2, 3),
    )
    lifetime = LifetimeState(
        lifecycle,
        HomeostasisManager(HomeostasisConstraints(structural_cooldown=750)),
        HeuristicDevelopmentController(),
        AdaptiveRuleRegulator(),
        ReplayBuffer(seed=83),
        global_step=500,
    )
    before = engine.state.model(x).detach().clone()
    path = tmp_path / "trained.pt"
    _save_training_checkpoint(path, engine, lifetime, 1, "XOR", {"test": True})
    restored_engine, restored_lifetime, metadata = restore_training_checkpoint(
        path, torch.device("cpu")
    )
    assert torch.equal(restored_engine.state.model(x), before)
    assert len(restored_engine.state.model.blocks) == 1
    assert not restored_engine.state.model.blocks[0].active
    assert restored_engine.state.global_step == 500
    assert restored_lifetime.homeostasis.constraints.structural_cooldown == 750
    assert metadata["task_id"] == "XOR"
    optimizer_parameters = {
        id(parameter)
        for group in restored_engine.state.optimizer.param_groups
        for parameter in group["params"]
    }
    assert optimizer_parameters == {
        id(parameter) for parameter in restored_engine.state.model.parameters()
    }
