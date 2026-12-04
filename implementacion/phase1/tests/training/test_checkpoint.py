from pathlib import Path

import torch
from torch.optim import AdamW

from neurodev.core.specs import OrganismSpec
from neurodev.core.state import TrainerState
from neurodev.models.factory import build_organism
from neurodev.models.mlp import build_mlp_architecture
from neurodev.training.checkpoint import load_checkpoint, save_checkpoint


def test_checkpoint_round_trip_without_training(tmp_path: Path) -> None:
    architecture = build_mlp_architecture("small")
    organism = build_organism(OrganismSpec("org_test", architecture))
    optimizer = AdamW(organism.parameters(), lr=3e-4)
    original = {name: value.detach().clone() for name, value in organism.state_dict().items()}
    state = TrainerState(global_step=9, epoch=2, current_task="task_1")
    path = tmp_path / "step_000009.pt"
    save_checkpoint(
        path,
        model=organism,
        optimizer=optimizer,
        trainer_state=state,
        resource_usage=organism.resources,
        architecture=architecture,
        config_hash="config_hash",
    )
    with torch.no_grad():
        for parameter in organism.parameters():
            parameter.add_(1.0)
    restored, resources = load_checkpoint(
        path,
        model=organism,
        optimizer=optimizer,
        expected_architecture_hash=architecture.architecture_hash,
        expected_config_hash="config_hash",
        restore_rng=False,
    )
    assert restored == state
    assert resources == organism.resources
    for name, value in organism.state_dict().items():
        assert torch.equal(value, original[name])
