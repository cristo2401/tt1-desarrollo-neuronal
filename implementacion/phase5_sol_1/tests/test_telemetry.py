from __future__ import annotations

import copy

import pytest
import torch

from neurodev_phase5sol1.telemetry import (
    OBSERVATION_FEATURES,
    TelemetryPoint,
    TelemetryWindow,
    predictive_entropy,
)


def _point(loss: float, score: float) -> TelemetryPoint:
    return TelemetryPoint(
        loss=loss,
        score=score,
        predictive_entropy=0.5,
        novelty=0.2,
        activation_rms=1.0,
        gradient_rms=0.1,
        retention_delta=-0.01,
        parameter_pressure=0.3,
        compute_pressure=0.4,
        structural_churn=0.0,
        age_fraction=0.1,
    )


def test_observation_is_detached_identity_free_and_has_slopes() -> None:
    window = TelemetryWindow(maximum_points=4)
    window.append(_point(2.0, 0.1))
    window.append(_point(1.0, 0.3))
    observation = window.observation()
    assert observation.feature_names == OBSERVATION_FEATURES
    assert observation.vector.requires_grad is False
    values = dict(zip(observation.feature_names, observation.vector.tolist(), strict=True))
    assert values["loss_slope"] < 0.0
    assert values["score_slope"] > 0.0


def test_state_roundtrip() -> None:
    first = TelemetryWindow(maximum_points=3)
    first.append(_point(1.0, 0.2))
    state = copy.deepcopy(first.state_dict())
    second = TelemetryWindow(maximum_points=3)
    second.load_state_dict(state)
    assert torch.equal(first.observation().vector, second.observation().vector)


def test_entropy_is_normalized() -> None:
    assert predictive_entropy(torch.zeros(4, 2)) == pytest.approx(1.0)
    assert predictive_entropy(torch.tensor([[20.0, -20.0]])) < 1e-4


def test_normalized_fields_reject_out_of_range() -> None:
    with pytest.raises(ValueError, match="normalized"):
        TelemetryPoint(
            loss=1.0,
            score=0.0,
            predictive_entropy=1.1,
            novelty=0.0,
            activation_rms=0.0,
            gradient_rms=0.0,
            retention_delta=0.0,
            parameter_pressure=0.0,
            compute_pressure=0.0,
            structural_churn=0.0,
            age_fraction=0.0,
        )
