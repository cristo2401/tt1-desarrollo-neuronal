"""Contratos tensoriales y ABI estable del nucleo Phase 5-SOL.1.

Las habilidades de este paquete operan exclusivamente sobre bancos fenotipicos
de ocho primitivas y 48 canales.  El contrato falla de forma cerrada ante
layouts mixtos, coordenadas no canonicas, mascaras ambiguas o una ABI distinta.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Final, cast

import torch
from neurodev_phase5sol.primitives import (
    PrimitiveBatch,
    PrimitiveLayout,
    PrimitiveRole,
)
from torch import Tensor

TOKEN_COUNT: Final = 8
MODEL_DIMENSION: Final = 48
GRID_HEIGHT: Final = 2
GRID_WIDTH: Final = 4
BOTTLENECK_DIMENSION: Final = 12
ATTENTION_HEADS: Final = 4
CAUSAL_KERNEL_SIZE: Final = 3
SKILL_ABI_SCHEMA: Final = "phase5-sol1-skill-abi-v1"


class SkillKind(StrEnum):
    """Conjunto cerrado de habilidades residentes en el organismo."""

    IDENTITY = "IDENTITY"
    BOTTLENECK_RESIDUAL = "BOTTLENECK_RESIDUAL"
    CAUSAL_CONV1D = "CAUSAL_CONV1D"
    GRID_CONV2D = "GRID_CONV2D"
    GLOBAL_ATTENTION = "GLOBAL_ATTENTION"
    CAUSAL_ATTENTION = "CAUSAL_ATTENTION"
    GATED_MEMORY = "GATED_MEMORY"


@dataclass(frozen=True, slots=True)
class SkillDescriptor:
    """Parte serializable del contrato de una habilidad."""

    kind: SkillKind
    allowed_layouts: tuple[PrimitiveLayout, ...]
    causal: bool
    stateful: bool
    parameterized: bool

    def __post_init__(self) -> None:
        if not self.allowed_layouts:
            raise ValueError("a skill must accept at least one layout")
        if len(set(self.allowed_layouts)) != len(self.allowed_layouts):
            raise ValueError("allowed layouts must be unique")

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind.value,
            "allowed_layouts": [layout.name for layout in self.allowed_layouts],
            "causal": self.causal,
            "stateful": self.stateful,
            "parameterized": self.parameterized,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> SkillDescriptor:
        _require_exact_keys(
            payload,
            {"kind", "allowed_layouts", "causal", "stateful", "parameterized"},
            "skill descriptor",
        )
        raw_layouts = _list(payload["allowed_layouts"], "allowed_layouts")
        if not all(isinstance(item, str) for item in raw_layouts):
            raise TypeError("allowed_layouts must contain strings")
        return cls(
            kind=SkillKind(_string(payload["kind"], "kind")),
            allowed_layouts=tuple(PrimitiveLayout[_string(item, "layout")] for item in raw_layouts),
            causal=_bool(payload["causal"], "causal"),
            stateful=_bool(payload["stateful"], "stateful"),
            parameterized=_bool(payload["parameterized"], "parameterized"),
        )


def reference_descriptors() -> tuple[SkillDescriptor, ...]:
    """Devuelve el conjunto cerrado y ordenado de habilidades de la ABI v1."""

    all_layouts = (
        PrimitiveLayout.SET,
        PrimitiveLayout.SEQUENCE,
        PrimitiveLayout.GRID,
    )
    return (
        SkillDescriptor(SkillKind.IDENTITY, all_layouts, True, False, False),
        SkillDescriptor(SkillKind.BOTTLENECK_RESIDUAL, all_layouts, True, False, True),
        SkillDescriptor(SkillKind.CAUSAL_CONV1D, (PrimitiveLayout.SEQUENCE,), True, False, True),
        SkillDescriptor(SkillKind.GRID_CONV2D, (PrimitiveLayout.GRID,), False, False, True),
        SkillDescriptor(SkillKind.GLOBAL_ATTENTION, all_layouts, False, False, True),
        SkillDescriptor(
            SkillKind.CAUSAL_ATTENTION,
            (PrimitiveLayout.SEQUENCE,),
            True,
            False,
            True,
        ),
        SkillDescriptor(SkillKind.GATED_MEMORY, all_layouts, True, True, True),
    )


@dataclass(frozen=True, slots=True)
class SkillABI:
    """ABI serializable que fija forma, geometria y semantica causal."""

    descriptors: tuple[SkillDescriptor, ...]
    schema: str = SKILL_ABI_SCHEMA
    token_count: int = TOKEN_COUNT
    model_dimension: int = MODEL_DIMENSION
    grid_height: int = GRID_HEIGHT
    grid_width: int = GRID_WIDTH
    bottleneck_dimension: int = BOTTLENECK_DIMENSION
    attention_heads: int = ATTENTION_HEADS
    causal_kernel_size: int = CAUSAL_KERNEL_SIZE

    def __post_init__(self) -> None:
        if self.schema != SKILL_ABI_SCHEMA:
            raise ValueError(f"unsupported skill ABI schema: {self.schema}")
        if self.token_count != TOKEN_COUNT or self.model_dimension != MODEL_DIMENSION:
            raise ValueError("Phase 5-SOL.1 ABI is fixed at [batch, 8, 48]")
        if self.grid_height != GRID_HEIGHT or self.grid_width != GRID_WIDTH:
            raise ValueError("Phase 5-SOL.1 GRID layout is fixed at 2x4")
        if self.bottleneck_dimension != BOTTLENECK_DIMENSION:
            raise ValueError("Phase 5-SOL.1 bottleneck is fixed at 12 channels")
        if self.attention_heads != ATTENTION_HEADS:
            raise ValueError("Phase 5-SOL.1 attention is fixed at four heads")
        if self.causal_kernel_size != CAUSAL_KERNEL_SIZE:
            raise ValueError("Phase 5-SOL.1 causal kernel is fixed at three steps")
        if self.grid_height * self.grid_width != self.token_count:
            raise ValueError("grid geometry must cover every primitive token")
        kinds = tuple(descriptor.kind for descriptor in self.descriptors)
        if kinds != tuple(SkillKind):
            raise ValueError("ABI descriptors must contain every skill in canonical order")
        if self.descriptors != reference_descriptors():
            raise ValueError("skill semantics are immutable inside ABI v1")

    @classmethod
    def reference(cls) -> SkillABI:
        return cls(descriptors=reference_descriptors())

    def descriptor(self, kind: SkillKind) -> SkillDescriptor:
        return self.descriptors[tuple(SkillKind).index(kind)]

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "token_count": self.token_count,
            "model_dimension": self.model_dimension,
            "grid_height": self.grid_height,
            "grid_width": self.grid_width,
            "bottleneck_dimension": self.bottleneck_dimension,
            "attention_heads": self.attention_heads,
            "causal_kernel_size": self.causal_kernel_size,
            "descriptors": [descriptor.to_dict() for descriptor in self.descriptors],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> SkillABI:
        _require_exact_keys(
            payload,
            {
                "schema",
                "token_count",
                "model_dimension",
                "grid_height",
                "grid_width",
                "bottleneck_dimension",
                "attention_heads",
                "causal_kernel_size",
                "descriptors",
            },
            "skill ABI",
        )
        raw_descriptors = _list(payload["descriptors"], "descriptors")
        return cls(
            schema=_string(payload["schema"], "schema"),
            token_count=_int(payload["token_count"], "token_count"),
            model_dimension=_int(payload["model_dimension"], "model_dimension"),
            grid_height=_int(payload["grid_height"], "grid_height"),
            grid_width=_int(payload["grid_width"], "grid_width"),
            bottleneck_dimension=_int(payload["bottleneck_dimension"], "bottleneck_dimension"),
            attention_heads=_int(payload["attention_heads"], "attention_heads"),
            causal_kernel_size=_int(payload["causal_kernel_size"], "causal_kernel_size"),
            descriptors=tuple(
                SkillDescriptor.from_dict(_mapping(item, "descriptor")) for item in raw_descriptors
            ),
        )

    def canonical_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)

    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class SkillResult:
    """Delta residual de una habilidad y, opcionalmente, su lectura de memoria."""

    delta: Tensor
    read_weights: Tensor | None = None
    next_memory: EpisodicMemoryState | None = None

    def __post_init__(self) -> None:
        if tuple(self.delta.shape[-2:]) != (TOKEN_COUNT, MODEL_DIMENSION):
            raise ValueError("skill delta must end in [8, 48]")
        if self.delta.ndim != 3 or not self.delta.is_floating_point():
            raise ValueError("skill delta must be a floating rank-three tensor")
        if not bool(torch.isfinite(self.delta).all()):
            raise ValueError("skill delta must be finite")
        if self.read_weights is not None:
            if (
                self.read_weights.ndim != 3
                or self.read_weights.shape[:2] != self.delta.shape[:2]
                or not self.read_weights.is_floating_point()
            ):
                raise ValueError("memory read weights must be floating [batch, 8, slots]")
            if self.read_weights.device != self.delta.device:
                raise ValueError("memory weights and delta must share a device")
            if not bool(torch.isfinite(self.read_weights).all()):
                raise ValueError("memory read weights must be finite")
        if self.next_memory is not None:
            if self.next_memory.values.shape[0] != self.delta.shape[0]:
                raise ValueError("episodic memory batch size must match skill delta")
            if (
                self.next_memory.values.device != self.delta.device
                or self.next_memory.values.dtype != self.delta.dtype
            ):
                raise ValueError("episodic memory and delta must share device and dtype")


@dataclass(frozen=True, slots=True)
class EpisodicMemoryState:
    """Estado rapido explicito; nunca forma parte del genoma ni del checkpoint."""

    values: Tensor

    def __post_init__(self) -> None:
        if (
            self.values.ndim != 2
            or self.values.shape[0] < 1
            or self.values.shape[1] != MODEL_DIMENSION
            or not self.values.is_floating_point()
        ):
            raise ValueError("episodic memory must be floating [batch, 48]")
        if not bool(torch.isfinite(self.values).all()):
            raise ValueError("episodic memory must be finite")

    @classmethod
    def zeros(cls, batch_size: int, *, like: Tensor) -> EpisodicMemoryState:
        if batch_size < 1:
            raise ValueError("batch size must be positive")
        return cls(
            torch.zeros(
                (batch_size, MODEL_DIMENSION),
                dtype=like.dtype,
                device=like.device,
            )
        )

    def detached(self) -> EpisodicMemoryState:
        """Corta BPTT entre segmentos sin introducir identidad de episodio."""

        return EpisodicMemoryState(self.values.detach())

    def reset(self) -> EpisodicMemoryState:
        return EpisodicMemoryState(torch.zeros_like(self.values))


def batch_layout(batch: PrimitiveBatch) -> PrimitiveLayout:
    """Obtiene un layout unico; los lotes heterogeneos se rechazan."""

    validate_primitive_batch(batch)
    code = int(batch.layout[0, 0].item())
    return PrimitiveLayout(code)


def validate_primitive_batch(batch: PrimitiveBatch) -> None:
    """Valida el banco fenotipico fijo, incluidos metadatos y geometria."""

    expected = (batch.batch_size, TOKEN_COUNT, MODEL_DIMENSION)
    if tuple(batch.values.shape) != expected:
        raise ValueError(f"skill input must have shape {expected}")
    if not bool((batch.role == int(PrimitiveRole.PHENOTYPE)).all()):
        raise ValueError("skills only accept PHENOTYPE primitives")
    first_layout = batch.layout[:, :1]
    if not bool((batch.layout == first_layout).all()):
        raise ValueError("a skill batch cannot mix primitive layouts")
    if not bool((first_layout == first_layout[:1]).all()):
        raise ValueError("all samples in a skill batch must share one layout")
    first_source = batch.source_type[:, :1]
    if not bool((batch.source_type == first_source).all()):
        raise ValueError("each sample must have one source modality")
    layout = PrimitiveLayout(int(first_layout[0, 0].item()))
    expected_coords = canonical_coords(layout, batch.batch_size, like=batch.values)
    tolerance = 8.0 * torch.finfo(batch.coords.dtype).eps
    if not bool(torch.allclose(batch.coords, expected_coords, rtol=0.0, atol=tolerance)):
        raise ValueError(f"coordinates are not canonical for {layout.name}")


def validate_skill_batch(abi: SkillABI, kind: SkillKind, batch: PrimitiveBatch) -> None:
    """Valida forma y compatibilidad antes de ejecutar una habilidad."""

    validate_primitive_batch(batch)
    layout = PrimitiveLayout(int(batch.layout[0, 0].item()))
    if layout not in abi.descriptor(kind).allowed_layouts:
        raise ValueError(f"{kind.value} is incompatible with {layout.name}")


def canonical_coords(layout: PrimitiveLayout, batch_size: int, *, like: Tensor) -> Tensor:
    if batch_size < 1:
        raise ValueError("batch size must be positive")
    if layout is PrimitiveLayout.GRID:
        y = torch.arange(GRID_HEIGHT, dtype=like.dtype, device=like.device)
        y = y.repeat_interleave(GRID_WIDTH)
        x = torch.arange(GRID_WIDTH, dtype=like.dtype, device=like.device)
        x = x.repeat(GRID_HEIGHT) / float(GRID_WIDTH - 1)
    elif layout is PrimitiveLayout.SEQUENCE:
        x = torch.linspace(0.0, 1.0, TOKEN_COUNT, dtype=like.dtype, device=like.device)
        y = torch.zeros_like(x)
    else:
        x = torch.zeros(TOKEN_COUNT, dtype=like.dtype, device=like.device)
        y = torch.zeros_like(x)
    coordinates = torch.stack((x, y), dim=-1)
    return coordinates.unsqueeze(0).expand(batch_size, -1, -1).contiguous()


def mask_delta(delta: Tensor, batch: PrimitiveBatch) -> Tensor:
    """Anula siempre las salidas correspondientes a primitivas invalidas."""

    if tuple(delta.shape) != tuple(batch.values.shape):
        raise ValueError("delta and PrimitiveBatch.values must have identical shapes")
    return delta.masked_fill(~batch.valid.unsqueeze(-1), 0.0)


def _require_exact_keys(payload: Mapping[str, object], expected: set[str], name: str) -> None:
    actual = set(payload)
    if actual != expected:
        missing = sorted(expected - actual)
        unknown = sorted(actual - expected)
        raise ValueError(f"{name} keys mismatch; missing={missing}, unknown={unknown}")


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be an object")
    return cast(dict[str, object], value)


def _list(value: object, name: str) -> list[object]:
    if not isinstance(value, list):
        raise TypeError(f"{name} must be a list")
    return cast(list[object], value)


def _string(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    return value


def _int(value: object, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    return value


def _bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a boolean")
    return value
