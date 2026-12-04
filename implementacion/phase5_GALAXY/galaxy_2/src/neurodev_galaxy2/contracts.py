"""Fail-closed, JSON-only contracts shared by the GALAXY.2 workers."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import cast

type JsonValue = None | bool | int | float | str | list[JsonValue] | dict[str, JsonValue]


class SearchMethod(StrEnum):
    ENUMERATIVE_P0 = "ENUMERATIVE_P0"
    UNIFORM_RANDOM_P0 = "UNIFORM_RANDOM_P0"
    RANDOM_MUTATION_WALK = "RANDOM_MUTATION_WALK"
    AGING_EVOLUTION = "AGING_EVOLUTION"
    MAP_ELITES = "MAP_ELITES"
    MAP_DESCRIPTOR_CONTROL = "MAP_DESCRIPTOR_CONTROL"


class SearchStratum(StrEnum):
    STATELESS = "STATELESS"
    CROSS_CALL_STATE = "CROSS_CALL_STATE"


class Rung(StrEnum):
    PROPOSAL = "PROPOSAL"
    SHORT = "SHORT"
    MEDIUM = "MEDIUM"
    LONG = "LONG"


class AtlasStatus(StrEnum):
    OBSERVED = "OBSERVED"
    QUARANTINED = "QUARANTINED"
    PROMISING = "PROMISING"
    REPLICATED = "REPLICATED"
    DOMINATED = "DOMINATED"
    FAILED = "FAILED"


class RejectionReason(StrEnum):
    SCHEMA_INVALID = "SCHEMA_INVALID"
    TYPE_INVALID = "TYPE_INVALID"
    ILLEGAL_EFFECT = "ILLEGAL_EFFECT"
    OVER_BUDGET = "OVER_BUDGET"
    DUPLICATE_CANONICAL = "DUPLICATE_CANONICAL"
    DUPLICATE_SEMANTIC = "DUPLICATE_SEMANTIC"
    NONFINITE_FORWARD = "NONFINITE_FORWARD"
    NONFINITE_GRADIENT = "NONFINITE_GRADIENT"
    STEP_NORM_VIOLATION = "STEP_NORM_VIOLATION"
    RUNTIME_PROGRAM_FAILURE = "RUNTIME_PROGRAM_FAILURE"
    SHORT_NOT_PROMOTED = "SHORT_NOT_PROMOTED"
    MEDIUM_NOT_PROMOTED = "MEDIUM_NOT_PROMOTED"
    INFRASTRUCTURE_FAILURE = "INFRASTRUCTURE_FAILURE"


@dataclass(frozen=True, slots=True)
class ResourceLimits:
    maximum_nodes: int = 48
    maximum_depth: int = 24
    maximum_parameters: int = 250_000
    maximum_parameter_bytes: int = 1_000_000
    maximum_state_bytes_per_example: int = 65_536
    maximum_forward_macs_per_example: int = 2_000_000
    maximum_activation_bytes_per_example: int = 4_194_304

    def __post_init__(self) -> None:
        if min(self.to_dict().values()) < 1:
            raise ValueError("all resource limits must be positive")

    def to_dict(self) -> dict[str, int]:
        return {
            "maximum_nodes": self.maximum_nodes,
            "maximum_depth": self.maximum_depth,
            "maximum_parameters": self.maximum_parameters,
            "maximum_parameter_bytes": self.maximum_parameter_bytes,
            "maximum_state_bytes_per_example": self.maximum_state_bytes_per_example,
            "maximum_forward_macs_per_example": self.maximum_forward_macs_per_example,
            "maximum_activation_bytes_per_example": self.maximum_activation_bytes_per_example,
        }


@dataclass(frozen=True, slots=True)
class SearchBudget:
    maximum_proposals: int = 4_096
    maximum_unique_short: int = 512
    short_updates: int = 32
    medium_top: int = 64
    medium_audit: int = 32
    medium_updates: int = 128
    medium_seeds: int = 3
    long_top: int = 8
    long_audit: int = 8
    long_updates: int = 512
    long_seeds: int = 8

    def __post_init__(self) -> None:
        values = self.to_dict().values()
        if min(values) < 1:
            raise ValueError("all search budgets must be positive")
        if self.medium_top + self.medium_audit > self.maximum_unique_short:
            raise ValueError("medium population exceeds short population")
        if self.long_top + self.long_audit > self.medium_top + self.medium_audit:
            raise ValueError("long population exceeds medium population")

    def to_dict(self) -> dict[str, int]:
        return {
            "maximum_proposals": self.maximum_proposals,
            "maximum_unique_short": self.maximum_unique_short,
            "short_updates": self.short_updates,
            "medium_top": self.medium_top,
            "medium_audit": self.medium_audit,
            "medium_updates": self.medium_updates,
            "medium_seeds": self.medium_seeds,
            "long_top": self.long_top,
            "long_audit": self.long_audit,
            "long_updates": self.long_updates,
            "long_seeds": self.long_seeds,
        }


@dataclass(frozen=True, slots=True)
class ProposalProbability:
    parent: float
    mutation_family: float
    opcode: float
    inputs: float
    attributes: float

    def __post_init__(self) -> None:
        for value in self.factors:
            if not math.isfinite(value) or value <= 0.0 or value > 1.0:
                raise ValueError("proposal probability factors must be in (0, 1]")

    @property
    def factors(self) -> tuple[float, ...]:
        return (self.parent, self.mutation_family, self.opcode, self.inputs, self.attributes)

    @property
    def joint(self) -> float:
        result = 1.0
        for value in self.factors:
            result *= value
        return result

    def to_dict(self) -> dict[str, JsonValue]:
        return {
            "parent": self.parent,
            "mutation_family": self.mutation_family,
            "opcode": self.opcode,
            "inputs": self.inputs,
            "attributes": self.attributes,
            "joint": self.joint,
        }


@dataclass(frozen=True, slots=True)
class CausalMetrics:
    endpoint_delta: float
    acquisition_auc_delta: float
    frozen_delta: float | None
    retention_delta: float | None
    maximum_damage: float | None
    recovery_auc_delta: float | None
    active_parameters: int
    forward_macs_per_example: int
    state_bytes_per_example: int
    adaptation_auc_delta: float | None = None

    def __post_init__(self) -> None:
        floats = (self.endpoint_delta, self.acquisition_auc_delta)
        if not all(math.isfinite(value) for value in floats):
            raise ValueError("causal metrics must be finite")
        optional = (
            self.frozen_delta,
            self.retention_delta,
            self.maximum_damage,
            self.recovery_auc_delta,
            self.adaptation_auc_delta,
        )
        if any(value is not None and not math.isfinite(value) for value in optional):
            raise ValueError("locked causal metrics must be finite or null")
        # Missing retention/damage/recovery is NOT evidence of safety. A frozen
        # endpoint alone must never manufacture those different measurements.
        if any(value is not None for value in optional[1:]) and self.frozen_delta is None:
            raise ValueError("post-training metrics require a frozen observation")
        if (
            min(self.active_parameters, self.forward_macs_per_example, self.state_bytes_per_example)
            < 0
        ):
            raise ValueError("resource metrics cannot be negative")

    @property
    def qualified(self) -> bool:
        # Discovery qualification cannot consult LOCKED/FROZEN outcomes.
        return True

    @property
    def locked_observed(self) -> bool:
        return self.frozen_delta is not None

    @property
    def final_safe(self) -> bool:
        return bool(
            self.locked_observed
            and self.retention_delta is not None
            and self.maximum_damage is not None
            and self.retention_delta >= -0.01
            and self.maximum_damage <= 0.02
        )

    @property
    def quality(self) -> float:
        if not self.qualified:
            return float("-inf")
        return 0.65 * self.endpoint_delta + 0.35 * self.acquisition_auc_delta

    def to_dict(self) -> dict[str, JsonValue]:
        return {
            "endpoint_delta": self.endpoint_delta,
            "acquisition_auc_delta": self.acquisition_auc_delta,
            "frozen_delta": self.frozen_delta,
            "retention_delta": self.retention_delta,
            "maximum_damage": self.maximum_damage,
            "recovery_auc_delta": self.recovery_auc_delta,
            "adaptation_auc_delta": self.adaptation_auc_delta,
            "active_parameters": self.active_parameters,
            "forward_macs_per_example": self.forward_macs_per_example,
            "state_bytes_per_example": self.state_bytes_per_example,
            "qualified": self.qualified,
            "locked_observed": self.locked_observed,
            "final_safe": self.final_safe,
            "quality": None if not self.qualified else self.quality,
        }


def canonical_json(value: Mapping[str, JsonValue]) -> str:
    _validate_json(value)
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def canonical_sha256(value: Mapping[str, JsonValue]) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def as_json_mapping(value: object, label: str = "payload") -> dict[str, JsonValue]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise TypeError(f"{label} must be an object with string keys")
    result = cast(dict[str, JsonValue], dict(value))
    _validate_json(result)
    return result


def _validate_json(value: object) -> None:
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("JSON floats must be finite")
        return
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("JSON object keys must be strings")
        for item in value.values():
            _validate_json(item)
        return
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for item in value:
            _validate_json(item)
        return
    raise TypeError(f"value is not JSON serializable: {type(value).__name__}")
