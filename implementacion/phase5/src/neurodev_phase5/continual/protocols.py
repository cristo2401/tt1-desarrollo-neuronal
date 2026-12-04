"""Protocolos CL no equivalentes y contratos de task ID/head."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class ContinualProtocolKind(StrEnum):
    TASK_INCREMENTAL = "TASK_INCREMENTAL"
    CLASS_INCREMENTAL = "CLASS_INCREMENTAL"
    BOUNDARY_AWARE_IDENTITY_BLIND = "BOUNDARY_AWARE_IDENTITY_BLIND"


@dataclass(frozen=True, slots=True)
class ContinualProtocol:
    kind: ContinualProtocolKind
    task_boundaries_known: bool
    task_id_at_inference: bool
    shared_head: bool

    def __post_init__(self) -> None:
        if self.kind is ContinualProtocolKind.CLASS_INCREMENTAL:
            if self.task_id_at_inference or not self.shared_head:
                raise ValueError("class-incremental requires shared head and no task ID")
        if self.kind is ContinualProtocolKind.BOUNDARY_AWARE_IDENTITY_BLIND:
            if not self.task_boundaries_known or self.task_id_at_inference:
                raise ValueError("boundary-aware protocol knows change but not identity")


TASK_INCREMENTAL = ContinualProtocol(
    ContinualProtocolKind.TASK_INCREMENTAL, True, True, False
)
CLASS_INCREMENTAL = ContinualProtocol(
    ContinualProtocolKind.CLASS_INCREMENTAL, True, False, True
)
BOUNDARY_ONLY = ContinualProtocol(
    ContinualProtocolKind.BOUNDARY_AWARE_IDENTITY_BLIND, True, False, True
)
