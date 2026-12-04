"""Identity-free, detached telemetry for developmental decisions."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Final

import torch
from torch import Tensor

from neurodev_phase5sol1.controller import DetachedObservation

OBSERVATION_FEATURES: Final = tuple(
    sorted(
        (
            "loss_level",
            "loss_slope",
            "score_slope",
            "predictive_entropy",
            "novelty",
            "activation_rms",
            "gradient_rms",
            "retention_delta",
            "parameter_pressure",
            "compute_pressure",
            "structural_churn",
            "age_fraction",
        )
    )
)


@dataclass(frozen=True, slots=True)
class TelemetryPoint:
    loss: float
    score: float
    predictive_entropy: float
    novelty: float
    activation_rms: float
    gradient_rms: float
    retention_delta: float
    parameter_pressure: float
    compute_pressure: float
    structural_churn: float
    age_fraction: float

    def __post_init__(self) -> None:
        values = self.to_dict().values()
        if any(not math.isfinite(value) for value in values):
            raise ValueError("telemetry values must be finite")
        bounded = (
            self.predictive_entropy,
            self.novelty,
            self.parameter_pressure,
            self.compute_pressure,
            self.structural_churn,
            self.age_fraction,
        )
        if any(value < 0.0 or value > 1.0 for value in bounded):
            raise ValueError("normalized telemetry must lie in [0, 1]")
        if self.activation_rms < 0.0 or self.gradient_rms < 0.0:
            raise ValueError("RMS telemetry must be non-negative")

    def to_dict(self) -> dict[str, float]:
        return {
            "loss": self.loss,
            "score": self.score,
            "predictive_entropy": self.predictive_entropy,
            "novelty": self.novelty,
            "activation_rms": self.activation_rms,
            "gradient_rms": self.gradient_rms,
            "retention_delta": self.retention_delta,
            "parameter_pressure": self.parameter_pressure,
            "compute_pressure": self.compute_pressure,
            "structural_churn": self.structural_churn,
            "age_fraction": self.age_fraction,
        }


class TelemetryWindow:
    def __init__(self, maximum_points: int = 16) -> None:
        if maximum_points < 2:
            raise ValueError("telemetry window requires at least two points")
        self.maximum_points = maximum_points
        self._points: deque[TelemetryPoint] = deque(maxlen=maximum_points)

    @property
    def points(self) -> tuple[TelemetryPoint, ...]:
        return tuple(self._points)

    def append(self, point: TelemetryPoint) -> None:
        self._points.append(point)

    def observation(self, *, device: torch.device | str | None = None) -> DetachedObservation:
        if not self._points:
            raise ValueError("cannot observe an empty telemetry window")
        latest = self._points[-1]
        loss_slope = _least_squares_slope([point.loss for point in self._points])
        score_slope = _least_squares_slope([point.score for point in self._points])
        values = {
            "loss_level": _signed_log1p(latest.loss),
            "loss_slope": _signed_log1p(loss_slope),
            "score_slope": _signed_log1p(score_slope),
            "predictive_entropy": latest.predictive_entropy,
            "novelty": latest.novelty,
            "activation_rms": math.log1p(latest.activation_rms),
            "gradient_rms": math.log1p(latest.gradient_rms),
            "retention_delta": latest.retention_delta,
            "parameter_pressure": latest.parameter_pressure,
            "compute_pressure": latest.compute_pressure,
            "structural_churn": latest.structural_churn,
            "age_fraction": latest.age_fraction,
        }
        observation = DetachedObservation.from_mapping(values, device=device)
        if observation.feature_names != OBSERVATION_FEATURES:
            raise RuntimeError("telemetry feature order drifted from the frozen schema")
        return observation

    def state_dict(self) -> dict[str, object]:
        return {
            "schema_version": "phase5-sol1-telemetry-window-v1",
            "maximum_points": self.maximum_points,
            "points": [point.to_dict() for point in self._points],
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        if state.get("schema_version") != "phase5-sol1-telemetry-window-v1":
            raise ValueError("unsupported telemetry state")
        if state.get("maximum_points") != self.maximum_points:
            raise ValueError("telemetry window capacity mismatch")
        raw = state.get("points")
        if not isinstance(raw, list) or len(raw) > self.maximum_points:
            raise ValueError("invalid telemetry points")
        restored: deque[TelemetryPoint] = deque(maxlen=self.maximum_points)
        for item in raw:
            if not isinstance(item, dict) or set(item) != {
                "loss",
                "score",
                "predictive_entropy",
                "novelty",
                "activation_rms",
                "gradient_rms",
                "retention_delta",
                "parameter_pressure",
                "compute_pressure",
                "structural_churn",
                "age_fraction",
            }:
                raise ValueError("invalid telemetry point schema")
            restored.append(TelemetryPoint(**{key: float(value) for key, value in item.items()}))
        self._points = restored


def predictive_entropy(logits: Tensor) -> float:
    if logits.ndim != 2 or logits.shape[1] < 2 or not logits.is_floating_point():
        raise ValueError("logits must be floating [batch, classes]")
    probabilities = torch.softmax(logits.detach().float(), dim=-1)
    entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum(dim=-1)
    normalized = entropy / math.log(logits.shape[1])
    return float(normalized.mean().cpu().item())


def tensor_rms(tensor: Tensor | None) -> float:
    if tensor is None or tensor.numel() == 0:
        return 0.0
    detached = tensor.detach().float()
    return float(torch.sqrt(torch.mean(detached.square()) + 1e-12).cpu().item())


def module_gradient_rms(parameters: list[Tensor]) -> float:
    gradients = [
        parameter.grad.detach().reshape(-1)
        for parameter in parameters
        if parameter.grad is not None
    ]
    if not gradients:
        return 0.0
    return tensor_rms(torch.cat(gradients))


def _least_squares_slope(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    x = torch.arange(len(values), dtype=torch.float64)
    y = torch.tensor(values, dtype=torch.float64)
    centered_x = x - x.mean()
    denominator = float(centered_x.square().sum().item())
    return float(torch.dot(centered_x, y - y.mean()).item() / denominator)


def _signed_log1p(value: float) -> float:
    return math.copysign(math.log1p(abs(value)), value)
