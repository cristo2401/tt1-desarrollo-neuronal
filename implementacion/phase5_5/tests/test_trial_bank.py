from __future__ import annotations

import torch

from neurodev_phase55.trial_bank import DESCRIPTOR_NAMES, batch_descriptors


def test_descriptors_have_fixed_finite_shape() -> None:
    values = batch_descriptors(torch.randn(8, 24, 16))
    assert len(values) == len(DESCRIPTOR_NAMES)
    assert torch.isfinite(torch.tensor(values)).all()


def test_descriptors_are_content_determined() -> None:
    observations = torch.randn(8, 24, 16)
    assert batch_descriptors(observations) == batch_descriptors(observations.clone())

