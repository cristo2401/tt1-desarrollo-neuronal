"""Resource-matched controls for the Phase 5-SOL.1 capability pilot.

This module is intentionally independent from the campaign runner.  It defines a
small, closed interface which a runner can consume later without importing any
controller, genome, phenotype or artifact implementation.  The accounting
convention is analytic: a multiply followed by an accumulation counts as one MAC;
normalisation, masking, pooling and elementwise nonlinearities are reported as
excluded from the proxy.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from itertools import pairwise
from typing import Final, Protocol, cast, runtime_checkable

import torch
from torch import Tensor, nn
from torch.nn import functional

from .contracts import MODEL_DIMENSION, TOKEN_COUNT

RESOURCE_PROFILE_SCHEMA: Final = "phase5-sol1-analytic-resource-profile-v1"
RESOURCE_WORK_SCHEMA: Final = "phase5-sol1-resource-work-plan-v1"
RESOURCE_MATCH_SCHEMA: Final = "phase5-sol1-static-resource-match-v1"
MAC_PROXY_METHOD: Final = "ANALYTIC_MULTIPLY_ACCUMULATE_PROXY_V1"
HEAD_KIND: Final = "MASKED_MEAN_LAYERNORM_LINEAR"
BACKWARD_MAC_MULTIPLIER: Final = 2
PARAMETER_MATCH_TOLERANCE: Final = 0.01
TRAIN_MAC_MATCH_TOLERANCE: Final = 0.05

_INPUT_FEATURES: Final = TOKEN_COUNT * MODEL_DIMENSION


def _canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha256(value: object) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _normalise_breakdown(
    value: Mapping[str, int] | Sequence[tuple[str, int]],
    *,
    expected_total: int,
    label: str,
) -> tuple[tuple[str, int], ...]:
    items = tuple(value.items()) if isinstance(value, Mapping) else tuple(value)
    if not items and expected_total != 0:
        raise ValueError(f"{label} must attribute every unit")
    names = tuple(name for name, _ in items)
    if any(not name for name in names) or len(set(names)) != len(names):
        raise ValueError(f"{label} names must be non-empty and unique")
    if any(isinstance(amount, bool) or not isinstance(amount, int) or amount < 0 for _, amount in items):
        raise ValueError(f"{label} amounts must be non-negative integers")
    if sum(amount for _, amount in items) != expected_total:
        raise ValueError(f"{label} must sum to {expected_total}")
    return tuple(sorted(items))


class ResourceControlKind(StrEnum):
    """Conditions whose resource interpretation is fixed by this module."""

    TARGET = "TARGET"
    NO_PRIMITIVES_RESOURCE_SHAM = "NO_PRIMITIVES_RESOURCE_SHAM"
    STATIC_PARAMETER_MATCHED = "STATIC_PARAMETER_MATCHED"
    STATIC_TRAIN_MAC_MATCHED = "STATIC_TRAIN_MAC_MATCHED"


class MatchObjective(StrEnum):
    RESIDENT_PARAMETERS = "RESIDENT_PARAMETERS"
    TRAIN_MACS_PER_STEP = "TRAIN_MACS_PER_STEP"


class ResourceMatchError(RuntimeError):
    """Raised when the preregistered grid contains no eligible static control."""


@dataclass(frozen=True, slots=True)
class ResourceWorkPlan:
    """The work units which must be identical across a causal and sham arm.

    ``probe_evaluations`` denotes batch-sized forward evaluations.  Search MACs
    are recorded explicitly because controller/search implementations need not
    have the same architecture as the task model.
    """

    optimizer_updates: int
    batches_per_update: int
    probe_evaluations: int
    search_work_units: int
    search_forward_macs: int
    search_backward_macs: int = 0
    schema: str = RESOURCE_WORK_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != RESOURCE_WORK_SCHEMA:
            raise ValueError(f"unsupported resource work schema: {self.schema}")
        values = (
            self.optimizer_updates,
            self.batches_per_update,
            self.probe_evaluations,
            self.search_work_units,
            self.search_forward_macs,
            self.search_backward_macs,
        )
        if any(isinstance(value, bool) or not isinstance(value, int) for value in values):
            raise TypeError("resource work counts must be integers")
        if any(value < 0 for value in values):
            raise ValueError("resource work counts must be non-negative")
        if self.optimizer_updates > 0 and self.batches_per_update < 1:
            raise ValueError("positive optimizer updates require at least one batch per update")
        if self.optimizer_updates == 0 and self.batches_per_update != 0:
            raise ValueError("batches_per_update must be zero when there are no updates")

    @property
    def training_batches(self) -> int:
        return self.optimizer_updates * self.batches_per_update

    def to_dict(self) -> dict[str, int | str]:
        return {
            "schema": self.schema,
            "optimizer_updates": self.optimizer_updates,
            "batches_per_update": self.batches_per_update,
            "training_batches": self.training_batches,
            "probe_evaluations": self.probe_evaluations,
            "search_work_units": self.search_work_units,
            "search_forward_macs": self.search_forward_macs,
            "search_backward_macs": self.search_backward_macs,
        }

    def sha256(self) -> str:
        return _sha256(self.to_dict())


@dataclass(frozen=True, slots=True)
class WorkReceipt:
    """Immutable proof that a caller consumed exactly a declared work plan."""

    plan: ResourceWorkPlan
    optimizer_updates: int
    training_batches: int
    probe_evaluations: int
    search_work_units: int
    search_forward_macs: int
    search_backward_macs: int

    def __post_init__(self) -> None:
        observed = (
            self.optimizer_updates,
            self.training_batches,
            self.probe_evaluations,
            self.search_work_units,
            self.search_forward_macs,
            self.search_backward_macs,
        )
        if any(isinstance(value, bool) or not isinstance(value, int) for value in observed):
            raise TypeError("observed work counts must be integers")
        if any(value < 0 for value in observed):
            raise ValueError("observed work counts must be non-negative")

    @property
    def is_exact(self) -> bool:
        return (
            self.optimizer_updates == self.plan.optimizer_updates
            and self.training_batches == self.plan.training_batches
            and self.probe_evaluations == self.plan.probe_evaluations
            and self.search_work_units == self.plan.search_work_units
            and self.search_forward_macs == self.plan.search_forward_macs
            and self.search_backward_macs == self.plan.search_backward_macs
        )

    def assert_exact(self) -> None:
        if not self.is_exact:
            raise RuntimeError(
                "resource sham work mismatch: "
                f"expected={self.plan.to_dict()} observed={self.observed_dict()}"
            )

    def observed_dict(self) -> dict[str, int]:
        return {
            "optimizer_updates": self.optimizer_updates,
            "training_batches": self.training_batches,
            "probe_evaluations": self.probe_evaluations,
            "search_work_units": self.search_work_units,
            "search_forward_macs": self.search_forward_macs,
            "search_backward_macs": self.search_backward_macs,
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "plan": self.plan.to_dict(),
            "plan_sha256": self.plan.sha256(),
            "observed": self.observed_dict(),
            "is_exact": self.is_exact,
        }

    def sha256(self) -> str:
        return _sha256(self.to_dict())


class WorkCounter:
    """Fail-closed mutable counter used while executing a resource sham."""

    def __init__(self, plan: ResourceWorkPlan) -> None:
        self.plan = plan
        self._optimizer_updates = 0
        self._training_batches = 0
        self._probe_evaluations = 0
        self._search_work_units = 0
        self._search_forward_macs = 0
        self._search_backward_macs = 0

    def record_optimizer_update(self, count: int = 1) -> None:
        self._optimizer_updates = self._add_bounded(
            self._optimizer_updates,
            count,
            self.plan.optimizer_updates,
            "optimizer updates",
        )

    def record_training_batch(self, count: int = 1) -> None:
        self._training_batches = self._add_bounded(
            self._training_batches,
            count,
            self.plan.training_batches,
            "training batches",
        )

    def record_probe(self, count: int = 1) -> None:
        self._probe_evaluations = self._add_bounded(
            self._probe_evaluations,
            count,
            self.plan.probe_evaluations,
            "probe evaluations",
        )

    def record_search_work(
        self,
        *,
        units: int = 1,
        forward_macs: int,
        backward_macs: int = 0,
    ) -> None:
        next_units = self._add_bounded(
            self._search_work_units,
            units,
            self.plan.search_work_units,
            "search work units",
        )
        next_forward_macs = self._add_bounded(
            self._search_forward_macs,
            forward_macs,
            self.plan.search_forward_macs,
            "search forward MACs",
        )
        next_backward_macs = self._add_bounded(
            self._search_backward_macs,
            backward_macs,
            self.plan.search_backward_macs,
            "search backward MACs",
        )
        self._search_work_units = next_units
        self._search_forward_macs = next_forward_macs
        self._search_backward_macs = next_backward_macs

    def receipt(self, *, require_exact: bool = True) -> WorkReceipt:
        receipt = WorkReceipt(
            plan=self.plan,
            optimizer_updates=self._optimizer_updates,
            training_batches=self._training_batches,
            probe_evaluations=self._probe_evaluations,
            search_work_units=self._search_work_units,
            search_forward_macs=self._search_forward_macs,
            search_backward_macs=self._search_backward_macs,
        )
        if require_exact:
            receipt.assert_exact()
        return receipt

    @staticmethod
    def _add_bounded(current: int, amount: int, maximum: int, label: str) -> int:
        if isinstance(amount, bool) or not isinstance(amount, int):
            raise TypeError(f"{label} increment must be an integer")
        if amount < 0:
            raise ValueError(f"{label} increment must be non-negative")
        result = current + amount
        if result > maximum:
            raise RuntimeError(f"{label} exceeded matched plan ({result} > {maximum})")
        return result


@dataclass(frozen=True, slots=True)
class ReadoutHeadSpec:
    """The head shared by the developmental target and both static controls."""

    output_dimension: int
    kind: str = HEAD_KIND

    def __post_init__(self) -> None:
        if self.kind != HEAD_KIND:
            raise ValueError(f"unsupported readout head: {self.kind}")
        if isinstance(self.output_dimension, bool) or not isinstance(self.output_dimension, int):
            raise TypeError("output dimension must be an integer")
        if self.output_dimension < 1:
            raise ValueError("output dimension must be positive")

    @property
    def resident_parameters(self) -> int:
        layer_norm = 2 * MODEL_DIMENSION
        linear = MODEL_DIMENSION * self.output_dimension + self.output_dimension
        return layer_norm + linear

    def forward_macs(self, batch_size: int) -> int:
        return batch_size * MODEL_DIMENSION * self.output_dimension

    def to_dict(self) -> dict[str, int | str]:
        return {"kind": self.kind, "output_dimension": self.output_dimension}


@dataclass(frozen=True, slots=True)
class AnalyticResourceProfile:
    """Serializable capacity and executed-work profile for one condition."""

    label: str
    control_kind: ResourceControlKind
    batch_size: int
    head: ReadoutHeadSpec
    resident_parameters: int
    active_parameters: int
    forward_macs_per_batch: int
    work_plan: ResourceWorkPlan
    resident_parameter_breakdown: tuple[tuple[str, int], ...]
    active_parameter_breakdown: tuple[tuple[str, int], ...]
    forward_mac_breakdown: tuple[tuple[str, int], ...]
    mac_proxy_method: str = MAC_PROXY_METHOD
    schema: str = RESOURCE_PROFILE_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != RESOURCE_PROFILE_SCHEMA:
            raise ValueError(f"unsupported resource profile schema: {self.schema}")
        if self.mac_proxy_method != MAC_PROXY_METHOD:
            raise ValueError(f"unsupported MAC proxy method: {self.mac_proxy_method}")
        if not self.label:
            raise ValueError("resource profile label is required")
        integer_values = (
            self.batch_size,
            self.resident_parameters,
            self.active_parameters,
            self.forward_macs_per_batch,
        )
        if any(isinstance(value, bool) or not isinstance(value, int) for value in integer_values):
            raise TypeError("profile counts must be integers")
        if self.batch_size < 1:
            raise ValueError("batch size must be positive")
        if self.resident_parameters < 0 or self.active_parameters < 0:
            raise ValueError("parameter counts must be non-negative")
        if self.active_parameters > self.resident_parameters:
            raise ValueError("active parameters cannot exceed resident parameters")
        if self.forward_macs_per_batch < 0:
            raise ValueError("forward MACs must be non-negative")
        object.__setattr__(
            self,
            "resident_parameter_breakdown",
            _normalise_breakdown(
                self.resident_parameter_breakdown,
                expected_total=self.resident_parameters,
                label="resident parameter breakdown",
            ),
        )
        object.__setattr__(
            self,
            "active_parameter_breakdown",
            _normalise_breakdown(
                self.active_parameter_breakdown,
                expected_total=self.active_parameters,
                label="active parameter breakdown",
            ),
        )
        object.__setattr__(
            self,
            "forward_mac_breakdown",
            _normalise_breakdown(
                self.forward_mac_breakdown,
                expected_total=self.forward_macs_per_batch,
                label="forward MAC breakdown",
            ),
        )

    @property
    def input_shape(self) -> tuple[int, int]:
        return (TOKEN_COUNT, MODEL_DIMENSION)

    @property
    def backward_macs_per_batch(self) -> int:
        return BACKWARD_MAC_MULTIPLIER * self.forward_macs_per_batch

    @property
    def training_macs_per_batch(self) -> int:
        return self.forward_macs_per_batch + self.backward_macs_per_batch

    @property
    def training_macs_per_step(self) -> int:
        return self.training_macs_per_batch * self.work_plan.batches_per_update

    @property
    def training_macs_total(self) -> int:
        return self.training_macs_per_step * self.work_plan.optimizer_updates

    @property
    def probe_macs_total(self) -> int:
        return self.forward_macs_per_batch * self.work_plan.probe_evaluations

    @property
    def search_macs_total(self) -> int:
        return self.work_plan.search_forward_macs + self.work_plan.search_backward_macs

    @property
    def total_macs(self) -> int:
        return self.training_macs_total + self.probe_macs_total + self.search_macs_total

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "label": self.label,
            "control_kind": self.control_kind.value,
            "input_shape": [TOKEN_COUNT, MODEL_DIMENSION],
            "batch_size": self.batch_size,
            "head": self.head.to_dict(),
            "resident_parameters": self.resident_parameters,
            "active_parameters": self.active_parameters,
            "resident_parameter_breakdown": dict(self.resident_parameter_breakdown),
            "active_parameter_breakdown": dict(self.active_parameter_breakdown),
            "mac_proxy": {
                "method": self.mac_proxy_method,
                "one_mac": "one_multiply_plus_accumulate",
                "excluded": ["normalization", "masking", "pooling", "elementwise_ops"],
                "backward_multiplier": BACKWARD_MAC_MULTIPLIER,
                "forward_macs_per_batch": self.forward_macs_per_batch,
                "backward_macs_per_batch": self.backward_macs_per_batch,
                "training_macs_per_batch": self.training_macs_per_batch,
                "training_macs_per_step": self.training_macs_per_step,
                "forward_breakdown": dict(self.forward_mac_breakdown),
            },
            "work_plan": self.work_plan.to_dict(),
            "training_macs_total": self.training_macs_total,
            "probe_macs_total": self.probe_macs_total,
            "search_macs_total": self.search_macs_total,
            "total_macs": self.total_macs,
        }

    def canonical_json(self) -> str:
        return _canonical_json(self.to_dict())

    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


@runtime_checkable
class AnalyticResourceProfileProvider(Protocol):
    """Runner-neutral integration boundary for future model implementations."""

    def analytic_resource_profile(
        self,
        *,
        batch_size: int,
        work_plan: ResourceWorkPlan,
        control_kind: ResourceControlKind,
        label: str,
    ) -> AnalyticResourceProfile: ...


def analytic_resource_profile_from_module(
    module: nn.Module,
    *,
    active_parameter_names: Sequence[str],
    forward_mac_breakdown: Mapping[str, int],
    batch_size: int,
    head: ReadoutHeadSpec,
    work_plan: ResourceWorkPlan,
    control_kind: ResourceControlKind,
    label: str,
) -> AnalyticResourceProfile:
    """Profiles unique tensors while requiring an explicit executed-parameter set.

    Parameter aliases are counted once, matching resident tensor storage.  The
    caller must declare which named tensors were active and provide the analytic
    forward-MAC terms; runtime hooks are intentionally avoided because they miss
    functional operators and can silently double-count reused modules.
    """

    named_parameters = dict(module.named_parameters())
    active_names = tuple(active_parameter_names)
    if len(set(active_names)) != len(active_names):
        raise ValueError("active parameter names must be unique")
    if any(not isinstance(name, str) or not name for name in active_names):
        raise TypeError("active parameter names must be non-empty strings")
    unknown = sorted(set(active_names) - set(named_parameters))
    if unknown:
        raise ValueError(f"unknown active parameter names: {unknown}")
    resident_breakdown = {
        name: parameter.numel() for name, parameter in named_parameters.items()
    }
    active_breakdown = {name: named_parameters[name].numel() for name in active_names}
    forward_macs = sum(forward_mac_breakdown.values())
    return AnalyticResourceProfile(
        label=label,
        control_kind=control_kind,
        batch_size=batch_size,
        head=head,
        resident_parameters=sum(resident_breakdown.values()),
        active_parameters=sum(active_breakdown.values()),
        forward_macs_per_batch=forward_macs,
        work_plan=work_plan,
        resident_parameter_breakdown=tuple(resident_breakdown.items()),
        active_parameter_breakdown=tuple(active_breakdown.items()),
        forward_mac_breakdown=tuple(forward_mac_breakdown.items()),
    )


class NoPrimitivesResourceSham(nn.Module):
    """Executes a primitive path but removes its causal forward contribution.

    ``shadow - shadow.detach()`` is exactly zero in the forward pass while retaining
    the shadow path in autograd.  Consequently the sham can receive the same
    optimizer updates and execute the same probes/search schedule without exposing
    primitive-derived features to the prediction.  Elementwise neutralisation is
    outside the declared MAC proxy and must not be interpreted as a capability
    baseline; this is a resource sham only.
    """

    def __init__(self, shadow_path: nn.Module) -> None:
        super().__init__()
        self.shadow_path = shadow_path

    def forward(self, values: Tensor) -> Tensor:
        _validate_values(values)
        shadow = self.shadow_path(values)
        if not isinstance(shadow, Tensor) or shadow.shape != values.shape:
            raise ValueError("resource sham shadow path must return the input shape")
        if not shadow.is_floating_point() or not bool(torch.isfinite(shadow).all()):
            raise ValueError("resource sham shadow path must return finite floating values")
        return values + (shadow - shadow.detach())


def no_primitives_sham_profile(
    reference: AnalyticResourceProfile,
    receipt: WorkReceipt,
    *,
    label: str = "no_primitives_resource_sham",
) -> AnalyticResourceProfile:
    """Copies a reference profile only after exact work parity is demonstrated."""

    receipt.assert_exact()
    if receipt.plan != reference.work_plan:
        raise RuntimeError("resource sham receipt does not use the reference work plan")
    return replace(
        reference,
        label=label,
        control_kind=ResourceControlKind.NO_PRIMITIVES_RESOURCE_SHAM,
    )


class SharedPrimitiveReadoutHead(nn.Module):
    """Masked-mean, LayerNorm and linear readout used by every static control."""

    def __init__(self, spec: ReadoutHeadSpec) -> None:
        super().__init__()
        self.spec = spec
        self.norm = nn.LayerNorm(MODEL_DIMENSION)
        self.linear = nn.Linear(MODEL_DIMENSION, spec.output_dimension)

    def forward(self, hidden: Tensor, valid: Tensor | None = None) -> Tensor:
        _validate_values(hidden)
        mask = _validate_mask(valid, batch_size=hidden.shape[0], device=hidden.device)
        if mask is None:
            pooled = hidden.mean(dim=1)
        else:
            expanded = mask.unsqueeze(-1)
            numerator = hidden.masked_fill(~expanded, 0.0).sum(dim=1)
            pooled = numerator / expanded.sum(dim=1).clamp_min(1)
        return cast(Tensor, self.linear(self.norm(pooled)))


@dataclass(frozen=True, slots=True)
class StaticCandidateSpec:
    """One member of a preregistered static architecture grid."""

    hidden_width: int
    hidden_layers: int
    head: ReadoutHeadSpec

    def __post_init__(self) -> None:
        values = (self.hidden_width, self.hidden_layers)
        if any(isinstance(value, bool) or not isinstance(value, int) for value in values):
            raise TypeError("static width and depth must be integers")
        if self.hidden_width < 1 or self.hidden_layers < 1:
            raise ValueError("static width and depth must be positive")

    @property
    def architecture_id(self) -> str:
        return (
            f"static_mlp_w{self.hidden_width}_d{self.hidden_layers}"
            f"_o{self.head.output_dimension}"
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "architecture_id": self.architecture_id,
            "hidden_width": self.hidden_width,
            "hidden_layers": self.hidden_layers,
            "input_shape": [TOKEN_COUNT, MODEL_DIMENSION],
            "head": self.head.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class ClosedStaticGrid:
    """Hashed candidate set; matching never synthesises an undeclared model."""

    name: str
    candidates: tuple[StaticCandidateSpec, ...]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("closed static grid name is required")
        if not self.candidates:
            raise ValueError("closed static grid must contain at least one candidate")
        identities = tuple(candidate.architecture_id for candidate in self.candidates)
        if len(set(identities)) != len(identities):
            raise ValueError("closed static grid candidates must be unique")
        heads = {candidate.head for candidate in self.candidates}
        if len(heads) != 1:
            raise ValueError("every closed-grid candidate must use the same readout head")

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "candidates": [candidate.to_dict() for candidate in self.candidates],
        }

    def sha256(self) -> str:
        return _sha256(self.to_dict())


class StaticPrimitiveControl(nn.Module):
    """Fully static MLP over [batch, 8, 48] with the shared readout head."""

    def __init__(self, spec: StaticCandidateSpec) -> None:
        super().__init__()
        self.spec = spec
        dimensions = [_INPUT_FEATURES]
        dimensions.extend([spec.hidden_width] * spec.hidden_layers)
        dimensions.append(_INPUT_FEATURES)
        self.trunk = nn.ModuleList(
            nn.Linear(input_dim, output_dim)
            for input_dim, output_dim in pairwise(dimensions)
        )
        self.head = SharedPrimitiveReadoutHead(spec.head)

    def forward(self, values: Tensor, valid: Tensor | None = None) -> Tensor:
        _validate_values(values)
        mask = _validate_mask(valid, batch_size=values.shape[0], device=values.device)
        if mask is None:
            masked = values
        else:
            masked = values.masked_fill(~mask.unsqueeze(-1), 0.0)
        working = masked.reshape(values.shape[0], _INPUT_FEATURES)
        for index, layer in enumerate(self.trunk):
            working = layer(working)
            if index + 1 < len(self.trunk):
                working = functional.gelu(working)
        delta = working.reshape(values.shape[0], TOKEN_COUNT, MODEL_DIMENSION)
        hidden = values + delta
        if mask is not None:
            hidden = torch.where(mask.unsqueeze(-1), hidden, values)
        return cast(Tensor, self.head(hidden, mask))

    def analytic_resource_profile(
        self,
        *,
        batch_size: int,
        work_plan: ResourceWorkPlan,
        control_kind: ResourceControlKind,
        label: str,
    ) -> AnalyticResourceProfile:
        return static_resource_profile(
            self.spec,
            batch_size=batch_size,
            work_plan=work_plan,
            control_kind=control_kind,
            label=label,
        )


def static_resource_profile(
    spec: StaticCandidateSpec,
    *,
    batch_size: int,
    work_plan: ResourceWorkPlan,
    control_kind: ResourceControlKind = ResourceControlKind.STATIC_PARAMETER_MATCHED,
    label: str | None = None,
) -> AnalyticResourceProfile:
    """Returns exact parameter counts and the declared linear-operation MAC proxy."""

    if isinstance(batch_size, bool) or not isinstance(batch_size, int):
        raise TypeError("batch size must be an integer")
    if batch_size < 1:
        raise ValueError("batch size must be positive")
    if control_kind not in {
        ResourceControlKind.STATIC_PARAMETER_MATCHED,
        ResourceControlKind.STATIC_TRAIN_MAC_MATCHED,
    }:
        raise ValueError("static profiles require a static control kind")

    dimensions = [_INPUT_FEATURES]
    dimensions.extend([spec.hidden_width] * spec.hidden_layers)
    dimensions.append(_INPUT_FEATURES)
    trunk_weights = sum(
        input_dim * output_dim
        for input_dim, output_dim in pairwise(dimensions)
    )
    trunk_biases = sum(dimensions[1:])
    head_norm = 2 * MODEL_DIMENSION
    head_linear = MODEL_DIMENSION * spec.head.output_dimension + spec.head.output_dimension
    resident_breakdown = {
        "trunk_weights": trunk_weights,
        "trunk_biases": trunk_biases,
        "head_layer_norm": head_norm,
        "head_linear": head_linear,
    }
    resident = sum(resident_breakdown.values())
    trunk_macs = batch_size * trunk_weights
    head_macs = spec.head.forward_macs(batch_size)
    mac_breakdown = {"trunk_linear": trunk_macs, "head_linear": head_macs}

    return AnalyticResourceProfile(
        label=spec.architecture_id if label is None else label,
        control_kind=control_kind,
        batch_size=batch_size,
        head=spec.head,
        resident_parameters=resident,
        active_parameters=resident,
        forward_macs_per_batch=trunk_macs + head_macs,
        work_plan=work_plan,
        resident_parameter_breakdown=tuple(resident_breakdown.items()),
        active_parameter_breakdown=tuple(resident_breakdown.items()),
        forward_mac_breakdown=tuple(mac_breakdown.items()),
    )


@dataclass(frozen=True, slots=True)
class StaticResourceMatch:
    """Performance-blind decision over a frozen candidate grid."""

    objective: MatchObjective
    tolerance: float
    relative_error: float
    target_profile_sha256: str
    grid_sha256: str
    candidate_count: int
    candidate: StaticCandidateSpec
    candidate_profile: AnalyticResourceProfile
    schema: str = RESOURCE_MATCH_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != RESOURCE_MATCH_SCHEMA:
            raise ValueError(f"unsupported resource match schema: {self.schema}")
        expected_tolerance = (
            PARAMETER_MATCH_TOLERANCE
            if self.objective is MatchObjective.RESIDENT_PARAMETERS
            else TRAIN_MAC_MATCH_TOLERANCE
        )
        expected_kind = (
            ResourceControlKind.STATIC_PARAMETER_MATCHED
            if self.objective is MatchObjective.RESIDENT_PARAMETERS
            else ResourceControlKind.STATIC_TRAIN_MAC_MATCHED
        )
        if not math.isfinite(self.tolerance) or self.tolerance < 0.0:
            raise ValueError("match tolerance must be finite and non-negative")
        if self.tolerance != expected_tolerance:
            raise ValueError("resource-match tolerances are fixed by objective")
        if not math.isfinite(self.relative_error) or self.relative_error < 0.0:
            raise ValueError("match relative error must be finite and non-negative")
        if self.relative_error > self.tolerance:
            raise ValueError("ineligible candidate cannot form a resource match")
        if self.candidate_profile.control_kind is not expected_kind:
            raise ValueError("candidate profile kind does not match the objective")
        if self.candidate_profile.head != self.candidate.head:
            raise ValueError("candidate and candidate profile heads differ")
        if self.candidate_count < 1:
            raise ValueError("candidate count must be positive")
        for label, digest in (
            ("target profile", self.target_profile_sha256),
            ("grid", self.grid_sha256),
        ):
            if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
                raise ValueError(f"{label} SHA-256 must be lowercase hexadecimal")

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "objective": self.objective.value,
            "tolerance": self.tolerance,
            "relative_error": self.relative_error,
            "target_profile_sha256": self.target_profile_sha256,
            "grid_sha256": self.grid_sha256,
            "candidate_count": self.candidate_count,
            "candidate": self.candidate.to_dict(),
            "candidate_profile": self.candidate_profile.to_dict(),
            "selection_uses_task_performance": False,
        }

    def sha256(self) -> str:
        return _sha256(self.to_dict())


@dataclass(frozen=True, slots=True)
class StaticControlMatches:
    parameter_matched: StaticResourceMatch
    train_mac_matched: StaticResourceMatch

    def __post_init__(self) -> None:
        if self.parameter_matched.objective is not MatchObjective.RESIDENT_PARAMETERS:
            raise ValueError("parameter_matched has the wrong objective")
        if self.train_mac_matched.objective is not MatchObjective.TRAIN_MACS_PER_STEP:
            raise ValueError("train_mac_matched has the wrong objective")
        if self.parameter_matched.grid_sha256 != self.train_mac_matched.grid_sha256:
            raise ValueError("static controls must come from the same closed grid")
        if (
            self.parameter_matched.target_profile_sha256
            != self.train_mac_matched.target_profile_sha256
        ):
            raise ValueError("static controls must match the same target profile")

    def to_dict(self) -> dict[str, object]:
        return {
            "parameter_matched": self.parameter_matched.to_dict(),
            "train_mac_matched": self.train_mac_matched.to_dict(),
        }

    def sha256(self) -> str:
        return _sha256(self.to_dict())


def match_static_control(
    target: AnalyticResourceProfile,
    grid: ClosedStaticGrid,
    objective: MatchObjective,
) -> StaticResourceMatch:
    """Selects the closest eligible grid member or fails explicitly."""

    expected_head = grid.candidates[0].head
    if target.head != expected_head:
        raise ResourceMatchError("closed static grid and target must use the same readout head")
    if objective is MatchObjective.RESIDENT_PARAMETERS:
        tolerance = PARAMETER_MATCH_TOLERANCE
        candidate_kind = ResourceControlKind.STATIC_PARAMETER_MATCHED
        target_value = target.resident_parameters
    elif objective is MatchObjective.TRAIN_MACS_PER_STEP:
        tolerance = TRAIN_MAC_MATCH_TOLERANCE
        candidate_kind = ResourceControlKind.STATIC_TRAIN_MAC_MATCHED
        target_value = target.training_macs_per_step
    else:  # pragma: no cover - StrEnum construction normally prevents this path.
        raise ValueError(f"unsupported match objective: {objective}")
    if target_value <= 0:
        raise ResourceMatchError(f"cannot match a non-positive target for {objective.value}")

    ranked: list[tuple[float, int, int, StaticCandidateSpec, AnalyticResourceProfile]] = []
    for candidate in grid.candidates:
        profile = static_resource_profile(
            candidate,
            batch_size=target.batch_size,
            work_plan=target.work_plan,
            control_kind=candidate_kind,
            label=f"{objective.value.lower()}::{candidate.architecture_id}",
        )
        candidate_value = (
            profile.resident_parameters
            if objective is MatchObjective.RESIDENT_PARAMETERS
            else profile.training_macs_per_step
        )
        relative_error = abs(candidate_value - target_value) / target_value
        ranked.append(
            (
                relative_error,
                candidate.hidden_layers,
                candidate.hidden_width,
                candidate,
                profile,
            )
        )
    relative_error, _, _, candidate, profile = min(ranked, key=lambda item: item[:3])
    if relative_error > tolerance:
        raise ResourceMatchError(
            f"no {objective.value} match in closed grid {grid.name!r}: "
            f"best_relative_error={relative_error:.8f}, tolerance={tolerance:.8f}, "
            f"candidate_count={len(grid.candidates)}, grid_sha256={grid.sha256()}"
        )
    return StaticResourceMatch(
        objective=objective,
        tolerance=tolerance,
        relative_error=relative_error,
        target_profile_sha256=target.sha256(),
        grid_sha256=grid.sha256(),
        candidate_count=len(grid.candidates),
        candidate=candidate,
        candidate_profile=profile,
    )


def match_static_controls(
    target: AnalyticResourceProfile,
    grid: ClosedStaticGrid,
) -> StaticControlMatches:
    """Builds both required controls from one immutable, performance-blind grid."""

    return StaticControlMatches(
        parameter_matched=match_static_control(
            target,
            grid,
            MatchObjective.RESIDENT_PARAMETERS,
        ),
        train_mac_matched=match_static_control(
            target,
            grid,
            MatchObjective.TRAIN_MACS_PER_STEP,
        ),
    )


def _validate_values(values: Tensor) -> None:
    if values.ndim != 3 or tuple(values.shape[-2:]) != (TOKEN_COUNT, MODEL_DIMENSION):
        raise ValueError("resource controls require floating [batch, 8, 48] inputs")
    if not values.is_floating_point() or not bool(torch.isfinite(values).all()):
        raise ValueError("resource controls require finite floating inputs")


def _validate_mask(valid: Tensor | None, *, batch_size: int, device: torch.device) -> Tensor | None:
    if valid is None:
        return None
    if valid.dtype is not torch.bool or valid.shape != (batch_size, TOKEN_COUNT):
        raise ValueError("valid mask must be boolean [batch, 8]")
    if valid.device != device:
        raise ValueError("valid mask and values must share a device")
    if not bool(valid.any(dim=1).all()):
        raise ValueError("every example must contain at least one valid token")
    return valid
