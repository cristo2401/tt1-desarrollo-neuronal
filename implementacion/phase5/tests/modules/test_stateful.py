from __future__ import annotations

import torch

from neurodev_phase5.modules.primitives import GRULite, StateCell
from neurodev_phase5.modules.signatures import ResetPolicy


def test_stateful_module_reset_per_sequence() -> None:
    module = GRULite(8, ResetPolicy.PER_SEQUENCE)
    inputs = torch.randn(2, 5, 8)
    first = module(inputs)
    assert module.ephemeral_state is not None
    module.reset_state()
    second = module(inputs)
    torch.testing.assert_close(first, second)


def test_state_does_not_leak_between_samples() -> None:
    module = StateCell(8, ResetPolicy.PER_SAMPLE)
    target = torch.randn(2, 5, 8)
    expected = module(target)
    module(torch.randn(2, 5, 8) * 100)
    observed = module(target)
    torch.testing.assert_close(expected, observed)


def test_checkpoint_preserves_persistent_state() -> None:
    module = GRULite(8)
    with torch.no_grad():
        next(module.parameters()).fill_(0.25)
    state = {key: value.clone() for key, value in module.state_dict().items()}
    restored = GRULite(8)
    restored.load_state_dict(state)
    assert all(torch.equal(state[key], value) for key, value in restored.state_dict().items())


def test_checkpoint_does_not_preserve_ephemeral_state() -> None:
    module = GRULite(8)
    module(torch.randn(2, 5, 8))
    assert module.ephemeral_state is not None
    restored = GRULite(8)
    restored.load_state_dict(module.state_dict())
    assert restored.ephemeral_state is None
