from __future__ import annotations

import torch
from neurodev_phase2.development.actions import PruneKind, StructuralAction
from neurodev_phase2.development.engine import StructuralEngine
from neurodev_phase2.development.identity import initial_snapshot
from neurodev_phase2.development.proposals import MutationProposal
from neurodev_phase2.development.transaction import OrganismState
from neurodev_phase2.models.dynamic_mlp import DynamicMLP

from neurodev_phase3.controllers.actions import DevelopmentAction, DevelopmentDecision
from neurodev_phase3.controllers.development_heuristic import HeuristicDevelopmentController
from neurodev_phase3.homeostasis.manager import HomeostasisManager
from neurodev_phase3.memory.replay_buffer import ReplayBuffer
from neurodev_phase3.organism.lifecycle import LifecycleRegistry
from neurodev_phase3.organism.lifetime import LifetimeOrchestrator, LifetimeState
from neurodev_phase3.regulation.adaptive_rules import AdaptiveRuleRegulator


def test_phase2_commit_creates_phase3_birth_without_training() -> None:
    torch.manual_seed(20)
    model = DynamicMLP(4, 8, 2).double()
    engine = StructuralEngine(
        OrganismState(
            model,
            torch.optim.AdamW(model.parameters()),
            initial_snapshot(model, ("hidden",)),
        )
    )
    structural = engine.mutate(
        MutationProposal("add-p3", StructuralAction.ADD_BLOCK),
        torch.randn(6, 4, dtype=torch.float64),
    )
    assert structural.committed
    lifetime = LifetimeState(
        LifecycleRegistry(),
        HomeostasisManager(),
        HeuristicDevelopmentController(),
        AdaptiveRuleRegulator(),
        ReplayBuffer(seed=1),
        global_step=1000,
    )
    decision = DevelopmentDecision(
        "d-add",
        1000,
        "synthetic",
        DevelopmentAction.ADD_BLOCK,
        DevelopmentAction.ADD_BLOCK,
        "hidden",
        1,
        (),
        ("CAPACITY_PRESSURE",),
    )
    LifetimeOrchestrator(lifetime).record_birth(
        decision,
        module_id="block-add-p3",
        module_type="ResidualMLPBlock",
        birth_mutation_id="add-p3",
        unit_ids=(),
        parameter_ids=tuple(
            name for name, _ in engine.state.model.named_parameters() if name.startswith("blocks.0")
        ),
        runtime_path="blocks.0",
    )
    assert lifetime.lifecycle.modules["block-add-p3"].lifecycle_state == "IMMATURE"


def test_dead_module_optimizer_state_is_removed() -> None:
    model = DynamicMLP(4, 8, 2).double()
    optimizer = torch.optim.AdamW(model.parameters())
    for parameter in model.parameters():
        optimizer.state[parameter] = {
            "step": torch.tensor(2.0),
            "exp_avg": torch.ones_like(parameter),
            "exp_avg_sq": torch.ones_like(parameter),
        }
    engine = StructuralEngine(OrganismState(model, optimizer, initial_snapshot(model, ("hidden",))))
    shadow = torch.randn(6, 4, dtype=torch.float64)
    widened = engine.mutate(
        MutationProposal("widen-for-death", StructuralAction.WIDEN, "hidden", new_size=10),
        shadow,
    )
    assert widened.committed
    retired_parameter_ids = {id(parameter) for parameter in engine.state.model.parameters()}
    compacted = engine.mutate(
        MutationProposal(
            "compact-to-dead",
            StructuralAction.PRUNE,
            "hidden",
            prune_kind=PruneKind.EXACT_MERGE,
        ),
        shadow,
    )
    assert compacted.committed
    active_ids = {id(parameter) for parameter in engine.state.model.parameters()}
    optimizer_ids = {
        id(parameter)
        for group in engine.state.optimizer.param_groups
        for parameter in group["params"]
    }
    optimizer_state_ids = {id(parameter) for parameter in engine.state.optimizer.state}
    assert retired_parameter_ids.isdisjoint(active_ids)
    assert retired_parameter_ids.isdisjoint(optimizer_ids)
    assert retired_parameter_ids.isdisjoint(optimizer_state_ids)
    assert optimizer_ids == active_ids
