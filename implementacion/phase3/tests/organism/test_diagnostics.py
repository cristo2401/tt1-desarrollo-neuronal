from __future__ import annotations

import math
from dataclasses import astuple

import pytest
import torch

from neurodev_phase3.models_for_tests import TinyProbeModel
from neurodev_phase3.organism.diagnostics import (
    ActivationProbe,
    ExponentialMovingAverage,
    cosine_redundancy,
    summarize_activation,
    summarize_gradients,
)


def test_diagnostic_ema_is_reproducible() -> None:
    first = ExponentialMovingAverage(0.8)
    second = ExponentialMovingAverage(0.8)
    values = (1.0, 2.0, 4.0, 3.0)
    assert [first.update(value) for value in values] == [second.update(value) for value in values]


def test_activation_statistics_are_finite() -> None:
    activation = torch.tensor([[0.0, 0.0], [1.0, 0.0], [2.0, 3.0]])
    statistics = summarize_activation(activation)
    assert statistics.usage == pytest.approx(2 / 3)
    assert 0 <= statistics.sparsity <= 1
    assert all(math.isfinite(value) for value in astuple(statistics))


def test_usage_measurement() -> None:
    activation = torch.tensor([[0.0, 0.0], [1.0, 0.0], [2.0, 3.0]])
    assert summarize_activation(activation).usage == pytest.approx(2 / 3)


def test_gradient_statistics_are_finite() -> None:
    gradients = (torch.tensor([1.0, -1.0, 0.5]),)
    weights = (torch.tensor([2.0, 2.0, 2.0]),)
    statistics = summarize_gradients(gradients, weights)
    assert statistics.available
    assert statistics.non_finite_count == 0
    assert statistics.norm > 0
    assert all(math.isfinite(value) for value in astuple(statistics)[:-1])


def test_missing_gradients_are_explicitly_unavailable() -> None:
    statistics = summarize_gradients((), ())
    assert not statistics.available
    assert statistics.norm == 0


def test_activation_probe_keeps_only_summaries() -> None:
    model = TinyProbeModel()
    output, summaries = ActivationProbe().observe(model, torch.ones(4, 2), ("hidden",))
    assert output.shape == (4, 2)
    assert set(summaries) == {"hidden"}
    assert not any(isinstance(value, torch.Tensor) for value in astuple(summaries["hidden"]))


def test_cosine_redundancy_known_controls() -> None:
    first = torch.tensor([1.0, 2.0, 3.0])
    assert cosine_redundancy(first, first) == pytest.approx(1.0)
    assert cosine_redundancy(first, -first) == pytest.approx(-1.0)
