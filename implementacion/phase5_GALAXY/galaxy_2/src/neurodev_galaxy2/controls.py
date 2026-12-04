"""Explicit parameter- and compute-matched static controls for Gate S."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from torch import Tensor, nn

from .contracts import JsonValue
from .r2_api import VerifiedProgram


class MatchStatus(StrEnum):
    MATCHED = "MATCHED"
    NO_FEASIBLE_MATCH = "NO_FEASIBLE_MATCH"


@dataclass(frozen=True, slots=True)
class StaticProfile:
    width: int
    resident_parameters: int
    forward_macs_per_example: int
    training_macs_per_example: int

    def to_dict(self) -> dict[str, JsonValue]:
        return {
            "width": self.width,
            "resident_parameters": self.resident_parameters,
            "forward_macs_per_example": self.forward_macs_per_example,
            "training_macs_per_example": self.training_macs_per_example,
        }


@dataclass(frozen=True, slots=True)
class ResourceMatch:
    target_parameters: int
    target_training_macs_per_example: int
    parameter_control: StaticProfile | None
    compute_control: StaticProfile | None
    parameter_mismatch: float | None
    compute_mismatch: float | None
    parameter_status: MatchStatus
    compute_status: MatchStatus

    def to_dict(self) -> dict[str, JsonValue]:
        return {
            "target_parameters": self.target_parameters,
            "target_training_macs_per_example": self.target_training_macs_per_example,
            "parameter_control": None if self.parameter_control is None else self.parameter_control.to_dict(),
            "compute_control": None if self.compute_control is None else self.compute_control.to_dict(),
            "parameter_mismatch": self.parameter_mismatch,
            "compute_mismatch": self.compute_mismatch,
            "parameter_status": self.parameter_status.value,
            "compute_status": self.compute_status.value,
            "one_control_is_claimed_to_match_both": False,
        }


class StaticTokenControl(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        if width < 1:
            raise ValueError("static control width must be positive")
        self.width = width
        self.down = nn.Linear(48, width)
        self.up = nn.Linear(width, 48)

    def forward(self, inputs: Tensor) -> Tensor:
        output = self.up(self.down(inputs).tanh())
        if not isinstance(output, Tensor):  # pragma: no cover - defensive torch typing boundary
            raise TypeError("static control returned a non-tensor value")
        return output

    @property
    def profile(self) -> StaticProfile:
        return static_profile(self.width)


def static_profile(width: int) -> StaticProfile:
    if width < 1:
        raise ValueError("static control width must be positive")
    # Two affine maps 48→width→48, including both bias vectors.
    parameters = 48 * width + width + width * 48 + 48
    forward = 8 * (48 * width + width * 48)
    return StaticProfile(width, parameters, forward, 3 * forward)


def match_static_controls(
    verified: VerifiedProgram,
    *,
    widths: tuple[int, ...] = tuple(range(1, 2049)),
    parameter_tolerance: float = 0.01,
    compute_tolerance: float = 0.05,
) -> ResourceMatch:
    if not widths or min(widths) < 1:
        raise ValueError("static resource grid must contain positive widths")
    if parameter_tolerance <= 0.0 or compute_tolerance <= 0.0:
        raise ValueError("resource tolerances must be positive")
    profiles = [static_profile(width) for width in widths]
    target_parameters = verified.cost.resident_parameters
    target_training = 3 * verified.cost.forward_macs_per_example
    parameter = min(
        profiles,
        key=lambda item: (abs(item.resident_parameters - target_parameters), item.width),
    )
    compute = min(
        profiles,
        key=lambda item: (abs(item.training_macs_per_example - target_training), item.width),
    )
    parameter_mismatch = _relative(parameter.resident_parameters, target_parameters)
    compute_mismatch = _relative(compute.training_macs_per_example, target_training)
    parameter_ok = parameter_mismatch <= parameter_tolerance
    compute_ok = compute_mismatch <= compute_tolerance
    return ResourceMatch(
        target_parameters,
        target_training,
        parameter if parameter_ok else None,
        compute if compute_ok else None,
        parameter_mismatch,
        compute_mismatch,
        MatchStatus.MATCHED if parameter_ok else MatchStatus.NO_FEASIBLE_MATCH,
        MatchStatus.MATCHED if compute_ok else MatchStatus.NO_FEASIBLE_MATCH,
    )


def _relative(observed: int, target: int) -> float:
    if target == 0:
        # Keep every audit payload finite and JSON-portable.  A non-zero
        # control against a zero target is maximally mismatched, not infinity.
        return 0.0 if observed == 0 else 1.0
    return abs(observed - target) / target
