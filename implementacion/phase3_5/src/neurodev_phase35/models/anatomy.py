"""Anatomías comparables y contabilidad teórica independiente del profiler."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

from neurodev_phase2.models.dynamic_mlp import DynamicMLP, ResidualMLPBlock


@dataclass(frozen=True, slots=True)
class ArchitectureSpec:
    input_features: int
    width: int
    classes: int
    residual_blocks: int = 0

    def __post_init__(self) -> None:
        if min(self.input_features, self.width, self.classes) <= 0:
            raise ValueError("architecture dimensions must be positive")
        if self.residual_blocks < 0:
            raise ValueError("residual block count cannot be negative")

    @property
    def parameters(self) -> int:
        base = self.input_features * self.width + self.width
        blocks = self.residual_blocks * (2 * self.width * self.width + 2 * self.width)
        output = self.width * self.classes + self.classes
        return base + blocks + output

    @property
    def forward_macs_per_example(self) -> int:
        return (
            self.input_features * self.width
            + self.residual_blocks * 2 * self.width * self.width
            + self.width * self.classes
        )

    @property
    def architecture_hash(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, int | str]:
        return {**asdict(self), "parameters": self.parameters, "hash": self.architecture_hash}

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> ArchitectureSpec:
        return cls(
            input_features=_as_int(payload["input_features"]),
            width=_as_int(payload["width"]),
            classes=_as_int(payload["classes"]),
            residual_blocks=_as_int(payload.get("residual_blocks", 0)),
        )


def build_model(spec: ArchitectureSpec) -> DynamicMLP:
    model = DynamicMLP(spec.input_features, spec.width, spec.classes)
    for _ in range(spec.residual_blocks):
        model.blocks.append(ResidualMLPBlock(spec.width))
    actual = sum(parameter.numel() for parameter in model.parameters())
    if actual != spec.parameters:
        raise AssertionError(f"parameter accounting mismatch: {actual} != {spec.parameters}")
    return model


def model_spec(model: DynamicMLP) -> ArchitectureSpec:
    return ArchitectureSpec(
        model.input_features,
        model.hidden_width,
        model.classes,
        len(model.blocks),
    )


def training_macs(spec: ArchitectureSpec, batch_size: int) -> int:
    """Forward + dos productos equivalentes de backward; misma convención para todos."""
    if batch_size <= 0:
        raise ValueError("batch size must be positive")
    return 3 * spec.forward_macs_per_example * batch_size


def closest_compute_spec(
    *,
    target_macs_per_step: float,
    input_features: int,
    classes: int,
    minimum_width: int,
    maximum_width: int,
    maximum_blocks: int,
    hard_parameter_cap: int,
) -> ArchitectureSpec:
    if target_macs_per_step <= 0:
        raise ValueError("target compute must be positive")
    candidates: list[tuple[float, int, ArchitectureSpec]] = []
    for blocks in range(maximum_blocks + 1):
        for width in range(minimum_width, maximum_width + 1):
            spec = ArchitectureSpec(input_features, width, classes, blocks)
            if spec.parameters > hard_parameter_cap:
                continue
            distance = abs(spec.forward_macs_per_example - target_macs_per_step)
            candidates.append((distance, spec.parameters, spec))
    if not candidates:
        raise ValueError("no feasible static compute-matched architecture")
    return min(candidates, key=lambda item: (item[0], item[1]))[2]


def _as_int(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise TypeError(f"expected integer-compatible value, got {type(value).__name__}")
    return int(value)
