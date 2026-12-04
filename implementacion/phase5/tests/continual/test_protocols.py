from __future__ import annotations

import torch
from torch import nn

from neurodev_phase5.continual.den_adapted import DENAdapted
from neurodev_phase5.continual.ewc import EWCReference
from neurodev_phase5.continual.progressive import ProgressiveTaskAware
from neurodev_phase5.continual.protocols import CLASS_INCREMENTAL


def test_ewc_protocol() -> None:
    model = nn.Linear(4, 2)
    parameters = {name: value.detach().clone() for name, value in model.named_parameters()}
    fisher = {name: torch.ones_like(value) for name, value in parameters.items()}
    reference = EWCReference(parameters, fisher)
    assert reference.penalty(model).item() == 0.0
    with torch.no_grad():
        model.weight.add_(0.1)
    assert reference.penalty(model).item() > 0.0
    assert not reference.config.task_aware


def test_progressive_task_id_protocol() -> None:
    progressive = ProgressiveTaskAware()
    first = progressive.add_task("task-a", 100)
    progressive.add_task("task-b", 120)
    assert progressive.task_id_required
    assert progressive.select("task-a") == first
    assert progressive.total_parameters == 220


def test_den_adapted_protocol() -> None:
    baseline = DENAdapted(loss_threshold=0.1, expansion_units=8)
    decision = baseline.propose(0.2, budget_available=True)
    assert baseline.baseline_id == "DEN_ADAPTED"
    assert not baseline.exact_den_reproduction
    assert decision.expand and decision.units == 8


def test_class_incremental_shared_head() -> None:
    assert CLASS_INCREMENTAL.shared_head
    assert not CLASS_INCREMENTAL.task_id_at_inference
