"""Vector hereditario tipado: pequeño, hasheable y separado de pesos somáticos."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Any


class GenomeBlock(StrEnum):
    DEVELOPMENT = "g_dev"
    LEARN = "g_learn"
    MUTATION = "g_mut"
    RESOURCE = "g_resource"


BLOCK_SLICES: dict[GenomeBlock, slice] = {
    GenomeBlock.DEVELOPMENT: slice(0, 24),
    GenomeBlock.LEARN: slice(24, 44),
    GenomeBlock.MUTATION: slice(44, 52),
    GenomeBlock.RESOURCE: slice(52, 64),
}

ACTIVE_PHASE4_BLOCKS = (GenomeBlock.DEVELOPMENT, GenomeBlock.LEARN)


@dataclass(frozen=True, slots=True)
class GenomeSpec:
    dimensions: int = 64
    lower_bound: float = -3.0
    upper_bound: float = 3.0
    schema_version: str = "1.0.0"

    def __post_init__(self) -> None:
        if self.dimensions != 64:
            raise ValueError("Phase 4 freezes a 64-dimensional typed genome")
        if self.lower_bound >= self.upper_bound:
            raise ValueError("genome bounds are invalid")


FROZEN_GENOME_SPEC = GenomeSpec()


@dataclass(frozen=True, slots=True)
class TypedGenome:
    genome_id: str
    lineage_id: str
    generation: int
    values: tuple[float, ...]
    parent_ids: tuple[str, ...] = ()
    birth_operation: str = "FOUNDER"
    schema_version: str = "1.0.0"

    def __post_init__(self) -> None:
        if not self.genome_id or not self.lineage_id:
            raise ValueError("genome and lineage IDs cannot be empty")
        if self.generation < 0:
            raise ValueError("generation cannot be negative")
        if len(self.values) != FROZEN_GENOME_SPEC.dimensions:
            raise ValueError("genome must have exactly 64 values")
        if not all(math.isfinite(value) for value in self.values):
            raise ValueError("genome contains a non-finite value")
        if any(
            value < FROZEN_GENOME_SPEC.lower_bound
            or value > FROZEN_GENOME_SPEC.upper_bound
            for value in self.values
        ):
            raise ValueError("genome value falls outside frozen clipping bounds")

    def block(self, block: GenomeBlock) -> tuple[float, ...]:
        region = BLOCK_SLICES[block]
        return self.values[region]

    @property
    def genome_hash(self) -> str:
        canonical = json.dumps(
            {
                "schema_version": self.schema_version,
                "values": self.values,
            },
            separators=(",", ":"),
            sort_keys=True,
        ).encode()
        return hashlib.sha256(canonical).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "genome_id": self.genome_id,
            "lineage_id": self.lineage_id,
            "generation": self.generation,
            "values": self.values,
            "parent_ids": self.parent_ids,
            "birth_operation": self.birth_operation,
            "schema_version": self.schema_version,
            "genome_hash": self.genome_hash,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> TypedGenome:
        genome = cls(
            genome_id=str(payload["genome_id"]),
            lineage_id=str(payload["lineage_id"]),
            generation=int(payload["generation"]),
            values=tuple(float(value) for value in payload["values"]),
            parent_ids=tuple(str(value) for value in payload["parent_ids"]),
            birth_operation=str(payload["birth_operation"]),
            schema_version=str(payload.get("schema_version", "1.0.0")),
        )
        expected_hash = payload.get("genome_hash")
        if expected_hash is not None and genome.genome_hash != expected_hash:
            raise ValueError("genome hash mismatch")
        return genome


def zero_founder(genome_id: str, lineage_id: str) -> TypedGenome:
    return TypedGenome(genome_id, lineage_id, 0, (0.0,) * 64)
