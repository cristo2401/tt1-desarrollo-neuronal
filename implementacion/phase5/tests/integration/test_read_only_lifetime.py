from __future__ import annotations

import torch

from neurodev_phase5.modules.primitives import (
    AttentionLite,
    Conv1DBlock,
    GRULite,
    MLPBlock,
)
from neurodev_phase5.routing.base import RoutingMode
from neurodev_phase5.routing.router import ContextRouter, RouteGroupExecutor, RouterConfig
from neurodev_phase5.tasks.structural_need_suite import StructuralNeed, StructuralNeedSuite


def test_full_lifetime_no_nan() -> None:
    suite = StructuralNeedSuite(20260819)
    batch = suite.sample(StructuralNeed.MIXED_UNLABELED, 16)
    branches = (
        Conv1DBlock(16),
        GRULite(16),
        AttentionLite(16),
        MLPBlock(16, 32),
    )
    group = RouteGroupExecutor(branches, (100, 200, 300, 100), (816, 1632, 1088, 1072))
    router = ContextRouter(RouterConfig(4, 16, top_k=1, flops_budget=300))
    summary = batch.observations.mean(dim=1)
    decision = router.decide(
        summary,
        RoutingMode.HARD,
        group.costs,
        group.parameters_per_branch,
    )
    with torch.inference_mode():
        output = group(batch.observations, decision)
    assert torch.isfinite(output).all()
    assert output.shape == batch.observations.shape
    assert not batch.task_id_given_to_model


def test_no_hard_budget_violation() -> None:
    branches = (Conv1DBlock(16), GRULite(16), AttentionLite(16), MLPBlock(16, 32))
    parameters = sum(parameter.numel() for module in branches for parameter in module.parameters())
    router = ContextRouter(RouterConfig(4, 16))
    total = parameters + sum(parameter.numel() for parameter in router.parameters())
    assert total < 1_500_000
