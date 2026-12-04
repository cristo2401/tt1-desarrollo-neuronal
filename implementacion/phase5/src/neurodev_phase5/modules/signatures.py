"""Firma funcional, estado temporal y costo de cada módulo tipado."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from neurodev_phase5.modules.tensor_spec import TensorSpec


class ResetPolicy(StrEnum):
    PER_SAMPLE = "PER_SAMPLE"
    PER_SEQUENCE = "PER_SEQUENCE"
    PER_TASK = "PER_TASK"


@dataclass(frozen=True, slots=True)
class StateSpec:
    shape: tuple[int | None, ...]
    reset_policy: ResetPolicy
    ephemeral: bool = True


@dataclass(frozen=True, slots=True)
class CostProfile:
    parameters: int
    flops_per_example: int
    activation_bytes_per_example: int

    def __post_init__(self) -> None:
        if min(self.parameters, self.flops_per_example, self.activation_bytes_per_example) < 0:
            raise ValueError("module costs cannot be negative")


@dataclass(frozen=True, slots=True)
class ModuleSignature:
    input_spec: TensorSpec
    output_spec: TensorSpec
    state_spec: StateSpec | None
    stateful: bool
    causal: bool
    supports_mask: bool
    cost: CostProfile

    def __post_init__(self) -> None:
        if self.stateful != (self.state_spec is not None):
            raise ValueError("stateful flag and state spec disagree")

    def to_dict(self) -> dict[str, Any]:
        state = None
        if self.state_spec is not None:
            state = {
                "shape": self.state_spec.shape,
                "reset_policy": self.state_spec.reset_policy.value,
                "ephemeral": self.state_spec.ephemeral,
            }
        return {
            "input_spec": self.input_spec.to_dict(),
            "output_spec": self.output_spec.to_dict(),
            "state_spec": state,
            "stateful": self.stateful,
            "causal": self.causal,
            "supports_mask": self.supports_mask,
            "cost": {
                "parameters": self.cost.parameters,
                "flops_per_example": self.cost.flops_per_example,
                "activation_bytes_per_example": self.cost.activation_bytes_per_example,
            },
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ModuleSignature:
        raw_state = payload["state_spec"]
        state = None
        if raw_state is not None:
            state = StateSpec(
                tuple(
                    value if value is None else int(value)
                    for value in raw_state["shape"]
                ),
                ResetPolicy(raw_state["reset_policy"]),
                bool(raw_state["ephemeral"]),
            )
        return cls(
            TensorSpec.from_dict(payload["input_spec"]),
            TensorSpec.from_dict(payload["output_spec"]),
            state,
            bool(payload["stateful"]),
            bool(payload["causal"]),
            bool(payload["supports_mask"]),
            CostProfile(**payload["cost"]),
        )
