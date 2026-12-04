from __future__ import annotations

import torch
from torch import nn

from neurodev_phase5.development.branch_morphism import (
    GatedBranch,
    register_new_module_parameters,
    remove_module_parameters,
)
from neurodev_phase5.graph.fusion import ConcatProjectionFusion
from neurodev_phase5.routing.base import RoutingMode
from neurodev_phase5.routing.router import ContextRouter, RouteGroupExecutor, RouterConfig


def test_branch_insertion_preserves_output() -> None:
    torch.manual_seed(1)
    old = nn.Linear(8, 8)
    inputs = torch.randn(4, 8)
    expected = old(inputs).detach().clone()
    branch = GatedBranch(old, nn.Linear(8, 8))
    torch.testing.assert_close(branch(inputs), expected, rtol=0.0, atol=0.0)


def test_new_branch_gate_starts_at_zero() -> None:
    branch = GatedBranch(nn.Identity(), nn.Linear(4, 4))
    assert branch.new_branch_gate.item() == 0.0


def test_zero_gate_can_receive_diagnostic_gradient_without_weight_update() -> None:
    branch = GatedBranch(nn.Identity(), nn.Linear(4, 4))
    gradient = torch.autograd.grad(branch(torch.randn(3, 4)).sum(), branch.new_branch_gate)[0]
    assert torch.isfinite(gradient)


def test_fusion_copy_initialization() -> None:
    fusion = ConcatProjectionFusion(8, 2)
    old = torch.randn(3, 8)
    new = torch.randn(3, 8)
    torch.testing.assert_close(fusion((old, new)), old, rtol=0.0, atol=0.0)


def test_router_insertion_preserves_old_route() -> None:
    router = ContextRouter(RouterConfig(2, 4, top_k=1), preserve_old_route=True)
    branches = RouteGroupExecutor((nn.Identity(), nn.Linear(4, 4)), (10, 10), (0, 20))
    inputs = torch.randn(5, 4)
    decision = router.decide(inputs, RoutingMode.HARD, (10, 10), (0, 20))
    assert decision.selected_indices == (0,)
    torch.testing.assert_close(branches(inputs, decision), inputs)


def test_optimizer_contains_new_module_params() -> None:
    old = nn.Linear(4, 4)
    new = nn.Linear(4, 4)
    optimizer = torch.optim.AdamW(old.parameters())
    added = register_new_module_parameters(optimizer, new.parameters())
    contained = {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}
    assert set(added).issubset(contained)


def test_pruned_branch_has_no_optimizer_state() -> None:
    old = nn.Linear(4, 4)
    new = nn.Linear(4, 4)
    optimizer = torch.optim.AdamW((*old.parameters(), *new.parameters()))
    for parameter in new.parameters():
        optimizer.state[parameter]["diagnostic"] = torch.ones_like(parameter)
    removed = tuple(new.parameters())
    remove_module_parameters(optimizer, removed)
    remaining = {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}
    assert all(id(parameter) not in remaining for parameter in removed)
    assert all(parameter not in optimizer.state for parameter in removed)
