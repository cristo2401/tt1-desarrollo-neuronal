from __future__ import annotations

import torch

from neurodev_phase45.data import _stratified_interleave


def test_probe_order_interleaves_classes() -> None:
    labels = torch.tensor([0, 0, 0, 1, 1, 1])
    indices = torch.arange(6)
    ordered = _stratified_interleave(indices, labels, (0, 1), 9)
    assert labels[ordered[:4]].tolist() == [0, 1, 0, 1]
    assert sorted(ordered.tolist()) == list(range(6))
