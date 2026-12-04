from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from neurodev_phase5sol.checkpoint import (
    TrainingCursor,
    load_training_checkpoint,
    model_state_sha256,
    save_training_checkpoint,
)


def test_checkpoint_roundtrip_restores_model_optimizer_rng_and_cursor(tmp_path: Path) -> None:
    random.seed(17)
    np.random.seed(17)
    torch.manual_seed(17)
    model = nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss = model(torch.randn(4, 3)).square().mean()
    loss.backward()
    optimizer.step()
    expected_hash = model_state_sha256(model)
    cursor = TrainingCursor("arena", 51001, 2, 19, 1216)
    path = tmp_path / "state.pt"
    config = {"iterations": 2, "slots": 8}
    data = {"arena": "a" * 64}
    blueprint = "b" * 64
    save_training_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        cursor=cursor,
        resolved_config=config,
        dataset_hashes=data,
        blueprint_hash=blueprint,
        extra_state={"events": 3},
    )
    expected_random = random.random()
    expected_numpy = float(np.random.random())
    expected_torch = torch.rand(3)

    with torch.no_grad():
        model.weight.zero_()
        model.bias.zero_()
    random.seed(99)
    np.random.seed(99)
    torch.manual_seed(99)
    restored_cursor, extra = load_training_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        expected_config=config,
        expected_dataset_hashes=data,
        expected_blueprint_hash=blueprint,
    )
    assert model_state_sha256(model) == expected_hash
    assert restored_cursor == cursor
    assert extra == {"events": 3}
    assert random.random() == expected_random
    assert float(np.random.random()) == expected_numpy
    assert torch.equal(torch.rand(3), expected_torch)


def test_checkpoint_rejects_hash_corruption_and_contract_mismatch(tmp_path: Path) -> None:
    model = nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    path = tmp_path / "state.pt"
    save_training_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        cursor=TrainingCursor("pilot", 1, 0, 0, 0),
        resolved_config={"x": 1},
        dataset_hashes={"data": "d" * 64},
        blueprint_hash="e" * 64,
    )
    sidecar = path.with_suffix(".pt.sha256.json")
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    payload["sha256"] = "0" * 64
    sidecar.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_training_checkpoint(
            path,
            model=model,
            optimizer=optimizer,
            expected_config={"x": 1},
            expected_dataset_hashes={"data": "d" * 64},
            expected_blueprint_hash="e" * 64,
        )
