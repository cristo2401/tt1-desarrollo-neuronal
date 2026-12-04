from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from neurodev_galaxy1.r2.checkpoint import (
    CheckpointIntegrityError,
    inspect_checkpoint,
    load_checkpoint,
    save_checkpoint,
)
from neurodev_galaxy1.r2.morphism import (
    ImplantationMode,
    NeutralImplant,
    identity_linear,
    widen_linear_pair,
    zero_extend_state,
)
from neurodev_galaxy1.r2.runtime import ReferenceInterpreter
from neurodev_galaxy1.r2.transaction import GalaxyTransaction, RuntimeBundle
from neurodev_galaxy1.r2.verify import verify_program

from .helpers import zero_branch_program


class IdentityParent(nn.Module):
    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs


def _bundle(seed: int = 43) -> RuntimeBundle:
    verified = verify_program(zero_branch_program())
    model = ReferenceInterpreter(verified, initialization_seed=seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    generator = torch.Generator(device="cpu").manual_seed(seed + 1)
    return RuntimeBundle(
        verified,
        model,
        optimizer,
        cursor={"step": 0, "sample": 0},
        generators={"train": generator},
        audit=[{"event": "BIRTH", "seed": seed}],
    )


def test_dormant_and_shadow_are_exactly_noncommitting() -> None:
    bundle = _bundle()
    candidate = bundle.model
    assert isinstance(candidate, ReferenceInterpreter)
    implant = NeutralImplant(IdentityParent(), candidate)
    inputs = torch.randn(2, 8, 48)
    rng_before = torch.get_rng_state().clone()
    dormant = implant(inputs)
    assert torch.equal(dormant.output, inputs)
    assert not dormant.branch_executed
    assert dormant.state_writes_committed == 0
    assert torch.equal(rng_before, torch.get_rng_state())
    implant.set_mode(ImplantationMode.SHADOW)
    shadow = implant(inputs)
    assert torch.equal(shadow.output, inputs)
    assert shadow.branch_executed
    assert shadow.shadow_output is not None
    assert shadow.state_writes_committed == 0


def test_identity_widening_and_state_extension_preserve_contracts() -> None:
    identity = identity_linear(7)
    inputs = torch.randn(5, 7)
    assert torch.equal(identity(inputs), inputs)
    first = nn.Linear(5, 3)
    second = nn.Linear(3, 4)
    widened_first, widened_second, receipt = widen_linear_pair(first, second, target_width=8)
    expected = second(torch.relu(first(torch.randn(6, 5))))
    sample = torch.randn(6, 5)
    expected = second(torch.relu(first(sample)))
    observed = widened_second(torch.relu(widened_first(sample)))
    assert torch.allclose(expected, observed, atol=1e-6, rtol=1e-6)
    assert receipt.target_width == 8
    state = torch.randn(2, 3)
    extended = zero_extend_state(state, 9)
    assert torch.equal(extended[:, :3], state)
    assert torch.count_nonzero(extended[:, 3:]) == 0


def test_double_buffer_rollback_and_commit() -> None:
    parent = _bundle()
    parent_hash = parent.sha256()
    transaction = GalaxyTransaction(parent)
    with torch.no_grad():
        next(transaction.candidate.model.parameters()).add_(1.0)
    transaction.candidate.cursor["step"] = 99
    restored, event = transaction.rollback(reason="fault injection")
    assert event.exact_parent
    assert restored is parent
    assert parent.sha256() == parent_hash

    transaction = GalaxyTransaction(parent)
    transaction.candidate.cursor["step"] = 1
    committed, event = transaction.commit()
    assert event.exact_parent
    assert committed.cursor["step"] == 1
    assert parent.cursor["step"] == 0


def test_complete_checkpoint_roundtrip_and_no_clobber(tmp_path: Path) -> None:
    bundle = _bundle()
    path = tmp_path / "complete.pt"
    backend = {"backend": "REFERENCE", "deterministic": True}
    report = save_checkpoint(path, bundle, step=0, backend_manifest=backend)
    inspected = inspect_checkpoint(path)
    assert inspected["bundle_sha256"] == report.bundle_sha256
    with pytest.raises(FileExistsError, match="overwrite"):
        save_checkpoint(path, bundle, step=0, backend_manifest=backend)

    expected_hash = bundle.sha256()
    with torch.no_grad():
        next(bundle.model.parameters()).add_(2.0)
    bundle.cursor["step"] = 8
    random.random()
    np.random.random()
    torch.rand(1)
    loaded = load_checkpoint(path, bundle, expected_backend_manifest=backend)
    assert loaded.exact_restore
    assert bundle.sha256() == expected_hash
    assert bundle.cursor["step"] == 0


def test_checkpoint_corruption_fails_before_target_mutation(tmp_path: Path) -> None:
    bundle = _bundle()
    path = tmp_path / "complete.pt"
    save_checkpoint(path, bundle, step=0, backend_manifest={"backend": "REFERENCE"})
    original_hash = bundle.sha256()
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 0x01
    path.write_bytes(bytes(data))
    with pytest.raises((CheckpointIntegrityError, RuntimeError, EOFError)):
        load_checkpoint(path, bundle, expected_backend_manifest={"backend": "REFERENCE"})
    assert bundle.sha256() == original_hash
