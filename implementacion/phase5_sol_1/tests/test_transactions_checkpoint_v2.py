from __future__ import annotations

import copy
import hashlib
import random
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import torch
from torch import Tensor, nn

from neurodev_phase5sol1.checkpoint_v2 import (
    CheckpointIntegrityError,
    CheckpointV2Targets,
    load_checkpoint_v2,
    save_checkpoint_v2,
)
from neurodev_phase5sol1.controller import CausalContextualBandit
from neurodev_phase5sol1.transactions import (
    StructuralTransaction,
    TransactionTargets,
    deep_clone_state,
    state_sha256,
)


class StateBox:
    def __init__(self, value: Mapping[str, Any]) -> None:
        self.value = dict(value)

    def state_dict(self) -> dict[str, Any]:
        return cast(dict[str, Any], deep_clone_state(self.value))

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        self.value = cast(dict[str, Any], deep_clone_state(state_dict))


class GrowingModel(nn.Module):
    """Stub que demuestra rollback de topologia mediante el Protocol."""

    def __init__(self) -> None:
        super().__init__()
        self.base = nn.Linear(2, 2)
        self.extra = nn.ModuleList()

    def forward(self, values: Tensor) -> Tensor:
        hidden = self.base(values)
        for module in self.extra:
            hidden = module(hidden)
        return hidden

    def transaction_snapshot(self) -> dict[str, Any]:
        return {
            "extra_count": len(self.extra),
            "state": deep_clone_state(self.state_dict()),
        }

    def restore_transaction_snapshot(self, snapshot: Any) -> None:
        payload = cast(Mapping[str, Any], snapshot)
        target_count = int(payload["extra_count"])
        while len(self.extra) > target_count:
            del self.extra[-1]
        while len(self.extra) < target_count:
            self.extra.append(nn.Linear(2, 2))
        self.load_state_dict(cast(Mapping[str, Tensor], payload["state"]), strict=True)


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _populate_optimizer(
    model: nn.Module,
) -> tuple[torch.optim.Adam, torch.optim.lr_scheduler.StepLR]:
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2)
    first_linear = next(module for module in model.modules() if isinstance(module, nn.Linear))
    loss = model(torch.ones(2, first_linear.in_features)).square().mean()
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    scheduler.step()
    return optimizer, scheduler


def test_transaction_rolls_back_every_state_and_rng_exactly() -> None:
    random.seed(123)
    np.random.seed(123)
    torch.manual_seed(123)
    generator = torch.Generator().manual_seed(123)
    model = GrowingModel()
    optimizer, scheduler = _populate_optimizer(model)
    scaler = StateBox({"scale": 1024.0})
    routing: dict[str, Any] = {"active": [0], "gate": 0.2}
    memory: dict[str, Any] = {"writes": 1, "slots": torch.ones(2)}
    controller = StateBox({"updates": 4, "posterior": torch.arange(3)})
    targets = TransactionTargets(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        routing=routing,
        memory=memory,
        controller=controller,
        generators={"train": generator},
    )

    transaction = StructuralTransaction(targets)
    with transaction:
        expected_random = random.random()
        expected_numpy = float(np.random.random())
        expected_torch = float(torch.rand(()).item())
        expected_generator = float(torch.rand((), generator=generator).item())
        with torch.no_grad():
            model.base.weight.add_(10.0)
        model.extra.append(nn.Linear(2, 2))
        optimizer.add_param_group({"params": model.extra[-1].parameters(), "lr": 0.2})
        optimizer.param_groups[0]["lr"] = 0.5
        scheduler.step()
        scaler.value["scale"] = 2.0
        routing["active"] = [1, 2]
        memory["slots"].zero_()
        controller.value["updates"] = 99
        random.random()
        np.random.random()
        torch.rand(())
        torch.rand((), generator=generator)

    assert len(model.extra) == 0
    assert len(optimizer.param_groups) == 1
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-3)
    assert scaler.value == {"scale": 1024.0}
    assert routing == {"active": [0], "gate": 0.2}
    torch.testing.assert_close(cast(Tensor, memory["slots"]), torch.ones(2))
    assert controller.value["updates"] == 4
    assert random.random() == expected_random
    assert float(np.random.random()) == expected_numpy
    assert float(torch.rand(()).item()) == expected_torch
    assert float(torch.rand((), generator=generator).item()) == expected_generator
    assert transaction.audit[-1].event == "ROLLBACK"
    assert transaction.audit[-1].exact
    assert transaction.audit[-1].before_sha256 == transaction.audit[-1].after_sha256


def test_transaction_commit_and_exception_paths() -> None:
    model = GrowingModel()
    targets = TransactionTargets(model=model)
    with StructuralTransaction(targets) as transaction:
        model.extra.append(nn.Linear(2, 2))
        event = transaction.commit(reason="causal_gate_passed")
    assert len(model.extra) == 1
    assert event.event == "COMMIT"

    with pytest.raises(RuntimeError, match="forced"), StructuralTransaction(targets):
        model.extra.append(nn.Linear(2, 2))
        raise RuntimeError("forced")
    assert len(model.extra) == 1


def test_checkpoint_v2_restores_full_resume_state_and_upstream_hashes(
    tmp_path: Path,
) -> None:
    random.seed(77)
    np.random.seed(77)
    torch.manual_seed(77)
    model = nn.Linear(3, 2)
    optimizer, scheduler = _populate_optimizer(model)
    controller = CausalContextualBandit(2, 2)
    curriculum: dict[str, Any] = {"stage": 3, "cursor": 19}
    bank: dict[str, Any] = {"occupied": [True, False], "generation": 4}
    scaler = StateBox({"scale": 512.0, "growth": 2})
    generator = torch.Generator().manual_seed(998)
    targets = CheckpointV2Targets(
        model=model,
        controller=controller,
        curriculum=curriculum,
        bank=bank,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        dataloader_generators={"acquisition": generator},
    )
    upstream = {
        "phase5": _digest("phase5-freeze"),
        "phase5.89": _digest("phase589-freeze"),
        "phase5-sol": _digest("phase5sol-freeze"),
    }
    checkpoint_path = tmp_path / "organism_v2.pt"
    write_report = save_checkpoint_v2(
        checkpoint_path,
        targets,
        step=123,
        audit=({"event": "BIRTH", "gene": "local_mix"},),
        upstream_hashes=upstream,
        metadata={"status": "TECHNICAL_TEST_ONLY"},
    )
    saved_model_hash = state_sha256(model.state_dict())
    expected_random = random.random()
    expected_numpy = float(np.random.random())
    expected_torch = float(torch.rand(()).item())
    expected_generator = float(torch.rand((), generator=generator).item())

    with torch.no_grad():
        model.weight.add_(50.0)
    controller.precision.add_(5.0)
    curriculum.clear()
    bank["generation"] = 99
    optimizer.param_groups[0]["lr"] = 0.9
    scheduler.step()
    scaler.value["scale"] = 1.0
    generator.manual_seed(1)
    random.random()
    np.random.random()
    torch.rand(())

    load_report = load_checkpoint_v2(
        checkpoint_path,
        targets,
        expected_upstream_hashes=upstream,
    )
    assert load_report.exact_restore
    assert load_report.step == 123
    assert load_report.payload_sha256 == write_report.payload_sha256
    assert load_report.file_sha256 == write_report.file_sha256
    assert load_report.audit[0]["event"] == "BIRTH"
    assert load_report.metadata["status"] == "TECHNICAL_TEST_ONLY"
    assert state_sha256(model.state_dict()) == saved_model_hash
    assert curriculum == {"stage": 3, "cursor": 19}
    assert bank == {"occupied": [True, False], "generation": 4}
    assert scaler.value["scale"] == 512.0
    assert random.random() == expected_random
    assert float(np.random.random()) == expected_numpy
    assert float(torch.rand(()).item()) == expected_torch
    assert float(torch.rand((), generator=generator).item()) == expected_generator

    before_rejected_load = copy.deepcopy(model.state_dict())
    wrong_upstream = dict(upstream)
    wrong_upstream["phase5"] = _digest("wrong")
    with pytest.raises(CheckpointIntegrityError, match="upstream"):
        load_checkpoint_v2(
            checkpoint_path,
            targets,
            expected_upstream_hashes=wrong_upstream,
        )
    assert state_sha256(model.state_dict()) == state_sha256(before_rejected_load)
