from __future__ import annotations

from pathlib import Path

import torch

from neurodev_phase36.controller import MemoryGrowthController
from neurodev_phase36.io import load_checkpoint, save_checkpoint
from neurodev_phase36.metrics import memory_metrics
from neurodev_phase36.models import ExpandableBranchMLP


def test_branch_insertion_is_exact_and_removal_restores_function() -> None:
    torch.manual_seed(7)
    model = ExpandableBranchMLP(12, 4, 3)
    inputs = torch.randn(11, 12)
    before = model(inputs).detach().clone()
    spec, branch = model.add_branch(8, 1)
    assert spec.birth_task == 1
    torch.testing.assert_close(before, model(inputs), atol=0.0, rtol=0.0)
    with torch.no_grad():
        branch.output.weight.fill_(0.01)
    changed = model(inputs).detach().clone()
    assert not torch.equal(before, changed)
    _, state = model.remove_branch(0)
    assert state
    torch.testing.assert_close(before, model(inputs), atol=0.0, rtol=0.0)


def test_controller_allows_overfit_and_requires_persistence() -> None:
    controller = MemoryGrowthController(
        warmup_steps=10,
        cooldown_steps=10,
        persistence_windows=2,
        plateau_window=2,
        plateau_relative_improvement=0.01,
        target_metric=0.8,
        pressure_threshold=0.4,
        branch_widths=(8, 16),
    )
    controller.start_task(0)
    first = controller.diagnose(
        local_step=10,
        train_metric_ema=0.99,
        development_loss=1.0,
        development_metric=0.2,
        previous_task_retention_pressure=0.0,
    )
    second = controller.diagnose(
        local_step=20,
        train_metric_ema=0.99,
        development_loss=1.0,
        development_metric=0.2,
        previous_task_retention_pressure=0.0,
    )
    third = controller.diagnose(
        local_step=30,
        train_metric_ema=0.99,
        development_loss=1.0,
        development_metric=0.2,
        previous_task_retention_pressure=0.0,
    )
    assert first.generalization_gap > 0.7
    assert not first.grow
    assert not second.grow
    assert third.grow
    assert controller.commit_growth(30) == 8


def test_memory_metrics_known_matrix() -> None:
    metrics = memory_metrics(
        [[0.8, 0.1, 0.1], [0.6, 0.7, 0.2], [0.5, 0.6, 0.9]],
        random_baseline=0.1,
    )
    assert metrics.final_average == (0.5 + 0.6 + 0.9) / 3
    assert abs(metrics.forgetting - 0.2) < 1e-12
    assert abs(metrics.backward_transfer + 0.2) < 1e-12


def test_checkpoint_roundtrip_with_pruned_lineage(tmp_path: Path) -> None:
    model = ExpandableBranchMLP(6, 3, 2)
    model.add_branch(4, 0)
    model.add_branch(8, 1)
    model.remove_branch(0)
    model.add_branch(16, 2)
    path = tmp_path / "model.pt"
    save_checkpoint(
        path,
        model,
        config={"runtime": {"seed": 1}},
        class_order=(0, 1),
        task_id=1,
        acquisition_matrix=[[0.5, 0.0], [0.4, 0.6]],
        tombstones=[],
    )
    restored, payload = load_checkpoint(path, torch.device("cpu"))
    assert payload["task_id"] == 1
    assert [item.branch_id for item in restored.branch_specs] == [
        "branch-001-t1-w8",
        "branch-002-t2-w16",
    ]
    inputs = torch.randn(5, 6)
    torch.testing.assert_close(model(inputs), restored(inputs))
