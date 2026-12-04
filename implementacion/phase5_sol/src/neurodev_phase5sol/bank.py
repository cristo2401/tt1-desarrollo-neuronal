"""Banco estructural fijo y metadatos auditables para discovery SOL.

El banco nunca cambia forma ni número de parámetros. Las transacciones sólo
modifican slices existentes y una máquina de estados explícita. Esta capa no
está conectada al organismo ni al protocolo confirmatorio.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from enum import StrEnum
from typing import cast

import torch
from torch import Tensor, nn

from neurodev_phase5sol.io import canonical_json_sha256
from neurodev_phase5sol.primitives import PrimitiveLayout, PrimitiveRole, PrimitiveSource


class BankTransitionError(RuntimeError):
    """Una acción viola el contrato de seguridad del banco."""


class SlotState(StrEnum):
    EMPTY = "EMPTY"
    IMMATURE = "IMMATURE"
    MATURE = "MATURE"
    DORMANT = "DORMANT"
    ARCHIVED = "ARCHIVED"


@dataclass(frozen=True, slots=True)
class SlotOwnership:
    """Ownership sin identidad de dataset, pero con contrato tensorial tipado."""

    source_type: PrimitiveSource
    role: PrimitiveRole
    layout: PrimitiveLayout
    namespace: str
    signature: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.namespace or not self.namespace.isidentifier():
            raise ValueError("ownership namespace must be an identifier")
        if not self.signature or any(size < 1 for size in self.signature):
            raise ValueError("ownership signature dimensions must be positive")

    def compatible_with(self, other: SlotOwnership) -> bool:
        return (
            self.source_type is other.source_type
            and self.role is other.role
            and self.layout is other.layout
            and self.signature == other.signature
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "source_type": self.source_type.name,
            "role": self.role.name,
            "layout": self.layout.name,
            "namespace": self.namespace,
            "signature": list(self.signature),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> SlotOwnership:
        signature_raw = payload.get("signature")
        if not isinstance(signature_raw, list) or not all(
            isinstance(value, int) and not isinstance(value, bool) for value in signature_raw
        ):
            raise TypeError("ownership signature must be a list of integers")
        return cls(
            source_type=PrimitiveSource[_require_str(payload, "source_type")],
            role=PrimitiveRole[_require_str(payload, "role")],
            layout=PrimitiveLayout[_require_str(payload, "layout")],
            namespace=_require_str(payload, "namespace"),
            signature=tuple(cast(list[int], signature_raw)),
        )


@dataclass(slots=True)
class SlotMetadata:
    index: int
    state: SlotState = SlotState.EMPTY
    age: int = 0
    uses: int = 0
    utility: float = 0.0
    redundancy: float = 0.0
    low_utility_evidence: int = 0
    redundancy_evidence: int = 0
    owner: SlotOwnership | None = None
    revision: int = 0

    @property
    def persistent_evidence(self) -> int:
        return min(self.low_utility_evidence, self.redundancy_evidence)

    def to_dict(self) -> dict[str, object]:
        return {
            "index": self.index,
            "state": self.state.value,
            "age": self.age,
            "uses": self.uses,
            "utility": self.utility,
            "redundancy": self.redundancy,
            "low_utility_evidence": self.low_utility_evidence,
            "redundancy_evidence": self.redundancy_evidence,
            "owner": None if self.owner is None else self.owner.to_dict(),
            "revision": self.revision,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> SlotMetadata:
        owner_raw = payload.get("owner")
        if owner_raw is not None and not isinstance(owner_raw, dict):
            raise TypeError("slot owner must be an object or null")
        return cls(
            index=_require_int(payload, "index"),
            state=SlotState(_require_str(payload, "state")),
            age=_require_int(payload, "age"),
            uses=_require_int(payload, "uses"),
            utility=_require_float(payload, "utility"),
            redundancy=_require_float(payload, "redundancy"),
            low_utility_evidence=_require_int(payload, "low_utility_evidence"),
            redundancy_evidence=_require_int(payload, "redundancy_evidence"),
            owner=(
                None
                if owner_raw is None
                else SlotOwnership.from_dict(cast(dict[str, object], owner_raw))
            ),
            revision=_require_int(payload, "revision"),
        )


class FixedSlotBank(nn.Module):
    """K slots físicos con ciclo de vida y evidencia persistente.

    ``trainable=False`` crea un buffer y no requiere migración de optimizador.
    ``trainable=True`` conserva exactamente la misma forma como ``Parameter``;
    el engine debe limpiar los momentos AdamW de cada slice reutilizada.
    """

    storage: Tensor

    def __init__(
        self,
        capacity: int,
        slot_shape: int | tuple[int, ...],
        *,
        trainable: bool = False,
        maturity_age: int = 2,
        maturity_uses: int = 1,
        persistent_evidence: int = 3,
        low_utility_threshold: float = 0.05,
        redundancy_threshold: float = 0.95,
    ) -> None:
        super().__init__()
        shape = (slot_shape,) if isinstance(slot_shape, int) else slot_shape
        if capacity < 1 or not shape or any(size < 1 for size in shape):
            raise ValueError("bank dimensions must be positive")
        if maturity_age < 1 or maturity_uses < 1 or persistent_evidence < 1:
            raise ValueError("lifecycle thresholds must be positive")
        if not 0.0 <= low_utility_threshold <= 1.0:
            raise ValueError("low utility threshold must be in [0, 1]")
        if not 0.0 <= redundancy_threshold <= 1.0:
            raise ValueError("redundancy threshold must be in [0, 1]")
        self.capacity = capacity
        self.slot_shape = tuple(shape)
        self.maturity_age = maturity_age
        self.maturity_uses = maturity_uses
        self.required_persistent_evidence = persistent_evidence
        self.low_utility_threshold = float(low_utility_threshold)
        self.redundancy_threshold = float(redundancy_threshold)
        values = torch.zeros((capacity, *shape))
        if trainable:
            self.storage = nn.Parameter(values)
        else:
            self.register_buffer("storage", values)
        self._metadata = [SlotMetadata(index=index) for index in range(capacity)]

    @property
    def is_trainable_storage(self) -> bool:
        return isinstance(self.storage, nn.Parameter)

    def slot(self, index: int) -> SlotMetadata:
        return deepcopy(self._record(index))

    def metadata_state(self) -> dict[str, object]:
        return {
            "schema": "phase5-sol-fixed-bank-metadata-v1",
            "capacity": self.capacity,
            "slot_shape": list(self.slot_shape),
            "slots": [record.to_dict() for record in self._metadata],
        }

    def metadata_sha256(self) -> str:
        return canonical_json_sha256(self.metadata_state())

    def load_metadata_state(self, payload: Mapping[str, object]) -> None:
        if payload.get("schema") != "phase5-sol-fixed-bank-metadata-v1":
            raise ValueError("unsupported fixed bank metadata schema")
        if _require_int(payload, "capacity") != self.capacity:
            raise ValueError("bank metadata capacity mismatch")
        shape_raw = payload.get("slot_shape")
        if not isinstance(shape_raw, list) or tuple(shape_raw) != self.slot_shape:
            raise ValueError("bank metadata slot shape mismatch")
        slots_raw = payload.get("slots")
        if not isinstance(slots_raw, list) or len(slots_raw) != self.capacity:
            raise ValueError("bank metadata must contain exactly K slots")
        restored: list[SlotMetadata] = []
        for item in slots_raw:
            if not isinstance(item, dict):
                raise TypeError("bank slot metadata must be an object")
            restored.append(SlotMetadata.from_dict(cast(dict[str, object], item)))
        self._metadata = restored
        self._assert_consistent()

    def observe(
        self,
        index: int,
        *,
        used: bool,
        utility: float,
        redundancy: float,
    ) -> SlotMetadata:
        self._require_mutation_context()
        if not math.isfinite(utility) or not 0.0 <= utility <= 1.0:
            raise ValueError("utility must be finite and in [0, 1]")
        if not math.isfinite(redundancy) or not 0.0 <= redundancy <= 1.0:
            raise ValueError("redundancy must be finite and in [0, 1]")
        record = self._record(index)
        if record.state in (SlotState.EMPTY, SlotState.ARCHIVED):
            raise BankTransitionError("EMPTY/ARCHIVED slots cannot accumulate evidence")
        record.age += 1
        record.uses += int(used)
        record.utility = float(utility)
        record.redundancy = float(redundancy)
        record.low_utility_evidence = (
            record.low_utility_evidence + 1
            if utility <= self.low_utility_threshold
            else 0
        )
        record.redundancy_evidence = (
            record.redundancy_evidence + 1
            if redundancy >= self.redundancy_threshold
            else 0
        )
        if (
            record.state is SlotState.IMMATURE
            and record.age >= self.maturity_age
            and record.uses >= self.maturity_uses
        ):
            record.state = SlotState.MATURE
            record.low_utility_evidence = 0
            record.redundancy_evidence = 0
        record.revision += 1
        return deepcopy(record)

    def birth(self, index: int, payload: Tensor, owner: SlotOwnership) -> tuple[int, ...]:
        self._require_mutation_context()
        record = self._record(index)
        if record.state is not SlotState.EMPTY:
            raise BankTransitionError("BIRTH requires an EMPTY slot")
        self._require_owner_shape(owner)
        self._write_payload(index, payload)
        self._reset_lifecycle(record, SlotState.IMMATURE, owner)
        return (index,)

    def dormant(self, index: int) -> tuple[int, ...]:
        self._require_mutation_context()
        record = self._record(index)
        if record.state is SlotState.IMMATURE:
            raise BankTransitionError("IMMATURE slots are protected")
        if record.state is not SlotState.MATURE:
            raise BankTransitionError("DORMANT requires a MATURE slot")
        record.state = SlotState.DORMANT
        record.revision += 1
        return ()

    def reactivate(self, index: int, owner: SlotOwnership | None = None) -> tuple[int, ...]:
        self._require_mutation_context()
        record = self._record(index)
        if record.state is not SlotState.DORMANT:
            raise BankTransitionError("REACTIVATE requires a DORMANT slot")
        if owner is not None and record.owner is not None and not record.owner.compatible_with(owner):
            raise BankTransitionError("REACTIVATE ownership is incompatible")
        record.state = SlotState.MATURE
        record.low_utility_evidence = 0
        record.redundancy_evidence = 0
        record.revision += 1
        return ()

    def merge(self, source: int, target: int) -> tuple[int, ...]:
        self._require_mutation_context()
        if source == target:
            raise BankTransitionError("MERGE requires two different slots")
        source_record = self._record(source)
        target_record = self._record(target)
        self._require_destructive_evidence(source_record, "MERGE")
        if target_record.state not in (SlotState.MATURE, SlotState.DORMANT):
            raise BankTransitionError("MERGE target must be MATURE or DORMANT")
        if source_record.owner is None or target_record.owner is None:
            raise BankTransitionError("MERGE requires typed ownership")
        if not source_record.owner.compatible_with(target_record.owner):
            raise BankTransitionError("MERGE ownership contracts are incompatible")
        with torch.no_grad():
            self.storage[target].copy_((self.storage[target] + self.storage[source]) * 0.5)
            self.storage[source].zero_()
        target_record.uses += source_record.uses
        target_record.utility = max(target_record.utility, source_record.utility)
        target_record.redundancy = 0.0
        target_record.low_utility_evidence = 0
        target_record.redundancy_evidence = 0
        target_record.revision += 1
        self._archive(source_record)
        return (source, target)

    def recycle_slot(
        self,
        index: int,
        payload: Tensor,
        owner: SlotOwnership,
    ) -> tuple[int, ...]:
        self._require_mutation_context()
        record = self._record(index)
        if record.state is SlotState.IMMATURE:
            raise BankTransitionError("IMMATURE slots are protected")
        if record.state is SlotState.DORMANT:
            self._require_destructive_evidence(record, "RECYCLE_SLOT")
        elif record.state is not SlotState.ARCHIVED:
            raise BankTransitionError("RECYCLE_SLOT requires DORMANT or ARCHIVED")
        self._require_owner_shape(owner)
        self._write_payload(index, payload)
        self._reset_lifecycle(record, SlotState.IMMATURE, owner)
        return (index,)

    def prune(self, index: int) -> tuple[int, ...]:
        self._require_mutation_context()
        record = self._record(index)
        self._require_destructive_evidence(record, "PRUNE")
        with torch.no_grad():
            self.storage[index].zero_()
        self._archive(record)
        return (index,)

    def _record(self, index: int) -> SlotMetadata:
        if index < 0 or index >= self.capacity:
            raise IndexError(f"slot {index} is outside fixed capacity {self.capacity}")
        return self._metadata[index]

    def _write_payload(self, index: int, payload: Tensor) -> None:
        if payload.shape != self.slot_shape:
            raise ValueError(f"payload shape must be {self.slot_shape}")
        if not payload.is_floating_point() or not bool(torch.isfinite(payload).all()):
            raise ValueError("payload must be finite and floating")
        with torch.no_grad():
            self.storage[index].copy_(
                payload.detach().to(device=self.storage.device, dtype=self.storage.dtype)
            )

    def _require_owner_shape(self, owner: SlotOwnership) -> None:
        if owner.signature != self.slot_shape:
            raise BankTransitionError(
                f"ownership signature {owner.signature} does not match slot shape {self.slot_shape}"
            )

    def _reset_lifecycle(
        self,
        record: SlotMetadata,
        state: SlotState,
        owner: SlotOwnership,
    ) -> None:
        record.state = state
        record.age = 0
        record.uses = 0
        record.utility = 0.0
        record.redundancy = 0.0
        record.low_utility_evidence = 0
        record.redundancy_evidence = 0
        record.owner = owner
        record.revision += 1

    def _archive(self, record: SlotMetadata) -> None:
        record.state = SlotState.ARCHIVED
        record.utility = 0.0
        record.redundancy = 1.0
        record.low_utility_evidence = 0
        record.redundancy_evidence = 0
        record.revision += 1

    def _require_destructive_evidence(self, record: SlotMetadata, action: str) -> None:
        if record.state is SlotState.IMMATURE:
            raise BankTransitionError("IMMATURE slots are protected")
        if record.state not in (SlotState.MATURE, SlotState.DORMANT):
            raise BankTransitionError(f"{action} requires a MATURE or DORMANT slot")
        if record.persistent_evidence < self.required_persistent_evidence:
            raise BankTransitionError(
                f"{action} requires {self.required_persistent_evidence} persistent evidence steps"
            )

    def _require_mutation_context(self) -> None:
        if not self.training:
            raise BankTransitionError("bank mutation is forbidden during eval")
        if torch.is_inference_mode_enabled():
            raise BankTransitionError("bank mutation is forbidden during inference")

    def _assert_consistent(self) -> None:
        if [record.index for record in self._metadata] != list(range(self.capacity)):
            raise ValueError("bank metadata indices are not canonical")
        for record in self._metadata:
            counters = (
                record.age,
                record.uses,
                record.low_utility_evidence,
                record.redundancy_evidence,
                record.revision,
            )
            if any(value < 0 for value in counters):
                raise ValueError("bank metadata counters cannot be negative")
            if not 0.0 <= record.utility <= 1.0 or not 0.0 <= record.redundancy <= 1.0:
                raise ValueError("bank utility/redundancy must be in [0, 1]")
            if record.state is SlotState.EMPTY and record.owner is not None:
                raise ValueError("EMPTY slots cannot have an owner")
            if record.state not in (SlotState.EMPTY, SlotState.ARCHIVED) and record.owner is None:
                raise ValueError("live slots require typed ownership")


def _require_str(payload: Mapping[str, object], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str):
        raise TypeError(f"{key} must be a string")
    return value


def _require_int(payload: Mapping[str, object], key: str) -> int:
    value = payload.get(key)
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{key} must be an integer")
    return value


def _require_float(payload: Mapping[str, object], key: str) -> float:
    value = payload.get(key)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{key} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{key} must be finite")
    return result
