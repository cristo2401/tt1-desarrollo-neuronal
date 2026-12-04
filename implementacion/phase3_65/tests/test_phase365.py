from __future__ import annotations

from pathlib import Path

import torch

from neurodev_phase365.controller import GrowthController
from neurodev_phase365.io import load_checkpoint, save_checkpoint
from neurodev_phase365.metrics import memory_summary
from neurodev_phase365.models import HeterogeneousOrganism


def test_shared_branch_insertion_is_exact_for_every_family() -> None:
    torch.manual_seed(1)
    model = HeterogeneousOrganism(16)
    model.add_family("a", 7, 3)
    model.add_family("b", 11, 5)
    inputs = {"a": torch.randn(8, 7), "b": torch.randn(8, 11)}
    before = {name: model(name, values).detach().clone() for name, values in inputs.items()}
    model.add_branch(32, 1)
    for name, values in inputs.items():
        assert torch.equal(before[name], model(name, values))


def test_explicit_heads_have_different_shapes_and_isolated_cores() -> None:
    model = HeterogeneousOrganism(8, isolated=True)
    model.add_family("text", 12, 4)
    model.add_family("time", 6, 2)
    assert model("text", torch.randn(3, 12)).shape == (3, 4)
    assert model("time", torch.randn(3, 6)).shape == (3, 2)
    assert len(model.isolated_cores) == 2


def test_controller_requires_persistent_plateau() -> None:
    controller = GrowthController(
        (16,),
        warmup=100,
        cooldown=100,
        persistence=2,
        plateau_window=3,
        plateau_relative_improvement=0.01,
        retention_trigger=0.10,
    )
    controller.start_stage()
    assert not controller.diagnose(100, 0.2, 0.8, 0.0).grow
    assert not controller.diagnose(200, 0.201, 0.8, 0.0).grow
    assert not controller.diagnose(300, 0.201, 0.8, 0.0).grow
    assert controller.diagnose(400, 0.201, 0.8, 0.0).grow


def test_checkpoint_roundtrip_and_memory_metrics(tmp_path: Path) -> None:
    model = HeterogeneousOrganism(8)
    model.add_family("a", 4, 2)
    model.add_branch(4, 0)
    path = tmp_path / "model.pt"
    matrix = [[0.8], [0.6, 0.7]]
    save_checkpoint(path, model, config={}, stage=1, matrix=matrix, tombstones=[])
    restored, payload = load_checkpoint(path, torch.device("cpu"))
    assert restored.architecture() == model.architecture()
    assert payload["matrix"] == matrix
    summary = memory_summary(matrix, [0.5, 0.5])
    assert summary["average_relative_retention"] == (0.75 + 1.0) / 2
