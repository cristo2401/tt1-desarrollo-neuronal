from __future__ import annotations

import torch
from torch import Tensor, nn

from neurodev_phase5.routing.base import (
    RoutingCondition,
    RoutingContext,
    RoutingMode,
    context_features,
)
from neurodev_phase5.routing.diagnostics import summarize_routes
from neurodev_phase5.routing.router import ContextRouter, RouteGroupExecutor, RouterConfig


class CountingLinear(nn.Module):
    def __init__(self, dimension: int) -> None:
        super().__init__()
        self.linear = nn.Linear(dimension, dimension)
        self.calls = 0

    def forward(self, inputs: Tensor) -> Tensor:
        self.calls += 1
        return self.linear(inputs)


def _router(branches: int = 3, top_k: int = 1, budget: int = 100) -> ContextRouter:
    torch.manual_seed(5)
    return ContextRouter(RouterConfig(branches, 8, top_k=top_k, flops_budget=budget))


def test_soft_router_probabilities_sum_one() -> None:
    probabilities = _router().probabilities(torch.randn(4, 8))
    assert torch.isfinite(probabilities).all()
    torch.testing.assert_close(probabilities.sum(), torch.tensor(1.0))


def test_hard_router_selects_exact_topk() -> None:
    router = _router(top_k=2)
    decision = router.decide(torch.randn(4, 8), RoutingMode.HARD, (10, 10, 10), (5, 5, 5))
    assert len(decision.selected_indices) == 2
    assert int(decision.mask.sum()) == 2


def test_budgeted_router_respects_flops() -> None:
    router = _router(top_k=2, budget=10)
    decision = router.decide(torch.randn(4, 8), RoutingMode.HARD, (7, 9, 8), (5, 5, 5))
    assert decision.flops_active <= 10
    assert len(decision.selected_indices) == 1


def test_inactive_module_forward_not_called() -> None:
    router = ContextRouter(RouterConfig(2, 8), preserve_old_route=True)
    first, second = CountingLinear(8), CountingLinear(8)
    group = RouteGroupExecutor((first, second), (10, 10), (10, 10))
    inputs = torch.randn(4, 8)
    decision = router.decide(inputs, RoutingMode.HARD, (10, 10), (10, 10))
    group(inputs, decision)
    assert first.calls == 1
    assert second.calls == 0


def test_inactive_module_receives_no_gradient() -> None:
    router = ContextRouter(RouterConfig(2, 8), preserve_old_route=True)
    first, second = CountingLinear(8), CountingLinear(8)
    group = RouteGroupExecutor((first, second), (10, 10), (10, 10))
    inputs = torch.randn(4, 8)
    decision = router.decide(inputs, RoutingMode.HARD, (10, 10), (10, 10))
    parameters = tuple(first.parameters()) + tuple(second.parameters())
    gradients = torch.autograd.grad(
        group(inputs, decision).sum(), parameters, allow_unused=True
    )
    split = len(tuple(first.parameters()))
    assert all(gradient is not None for gradient in gradients[:split])
    assert all(gradient is None for gradient in gradients[split:])


def test_router_gradient_is_finite() -> None:
    router = _router()
    branches = tuple(CountingLinear(8) for _ in range(3))
    group = RouteGroupExecutor(branches, (10, 10, 10), (10, 10, 10))
    inputs = torch.randn(4, 8)
    decision = router.decide(inputs, RoutingMode.SOFT, (10, 10, 10), (10, 10, 10))
    gradients = torch.autograd.grad(group(inputs, decision).square().mean(), router.parameters())
    assert all(torch.isfinite(gradient).all() for gradient in gradients)


def test_immature_module_receives_minimum_traffic() -> None:
    router = ContextRouter(RouterConfig(3, 8), preserve_old_route=True)
    decision = router.decide(
        torch.randn(4, 8),
        RoutingMode.HARD,
        (10, 10, 10),
        (10, 10, 10),
        immature_indices=(2,),
        development_step=0,
    )
    assert decision.selected_indices == (2,)


def test_router_collapse_is_detected() -> None:
    diagnostics = summarize_routes(
        ((0,),) * 100,
        (0.99, 0.01),
        flops_active=(10,) * 100,
        flops_all=20,
    )
    assert diagnostics.collapsed


def test_route_decision_is_reproducible() -> None:
    first = _router()
    second = _router()
    summary = torch.randn(4, 8)
    left = first.decide(summary, RoutingMode.HARD, (10, 10, 10), (10, 10, 10))
    right = second.decide(summary, RoutingMode.HARD, (10, 10, 10), (10, 10, 10))
    assert left.selected_indices == right.selected_indices
    torch.testing.assert_close(left.probabilities, right.probabilities)


def test_task_id_is_not_passed_in_contextual_mode() -> None:
    left = RoutingContext(0.1, 0.2, 0.3, 0.4, 0.5, task_id_for_analysis_only="A")
    right = RoutingContext(0.1, 0.2, 0.3, 0.4, 0.5, task_id_for_analysis_only="B")
    left_features = context_features(left, RoutingCondition.CONTEXTUAL)
    right_features = context_features(right, RoutingCondition.CONTEXTUAL)
    torch.testing.assert_close(left_features, right_features)
    assert left_features.numel() == 5
