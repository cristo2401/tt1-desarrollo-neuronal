from __future__ import annotations

from pathlib import Path

import torch
from neurodev_phase2.development.identity import initial_snapshot
from neurodev_phase2.development.transaction import OrganismState

from neurodev_phase35.control.capacity_controller import (
    CapacityController,
    CapacityControllerConfig,
)
from neurodev_phase35.experiments.checkpoint import restore_model, save_checkpoint
from neurodev_phase35.models.anatomy import ArchitectureSpec, build_model


def test_checkpoint_reconstructs_logits_exactly(tmp_path: Path) -> None:
    torch.manual_seed(4)
    spec = ArchitectureSpec(8, 6, 3, 1)
    model = build_model(spec)
    optimizer = torch.optim.AdamW(model.parameters())
    observations = torch.randn(5, 8)
    loss = model(observations).square().mean()
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    controller = CapacityController(
        CapacityControllerConfig(
            10, 10, 1, 2, 0.01, 0.7, 0.2, 0.1, 0.5, 0.001, (6, 12), 1, 10000
        )
    )
    state = OrganismState(model, optimizer, initial_snapshot(model, ("hidden",)), global_step=1)
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(
        path,
        organism=state,
        controller=controller,
        stream_state={},
        config={},
        growth_events=[],
        counters={},
    )
    restored, payload = restore_model(path, torch.device("cpu"))
    assert payload["global_step"] == 1
    assert torch.equal(model(observations), restored(observations))
