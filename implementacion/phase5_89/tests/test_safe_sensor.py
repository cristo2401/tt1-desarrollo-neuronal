from __future__ import annotations

import torch

from neurodev_phase589.models import FamilySpec, SafeGatedSensoryGenome


def test_modal_residual_is_initially_exactly_neutral() -> None:
    specs = [FamilySpec("k49lt", 784, 49, "vision")]
    modal = SafeGatedSensoryGenome(specs, modal=True)
    generic = modal.linear["k49lt"]
    values = torch.randn(3, 784)
    assert torch.equal(modal.sensory_tokens("k49lt", values), generic("k49lt", values))
