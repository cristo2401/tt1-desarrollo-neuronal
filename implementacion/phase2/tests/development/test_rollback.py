from __future__ import annotations

import random

import numpy as np
import torch

from neurodev_phase2.development.rollback import capture_rng, restore_rng


def test_rollback_restores_rng() -> None:
    random.seed(9)
    np.random.seed(9)
    torch.manual_seed(9)
    snapshot = capture_rng()
    expected = (random.random(), float(np.random.random()), float(torch.rand(1).item()))
    restore_rng(snapshot)
    actual = (random.random(), float(np.random.random()), float(torch.rand(1).item()))
    assert actual == expected
