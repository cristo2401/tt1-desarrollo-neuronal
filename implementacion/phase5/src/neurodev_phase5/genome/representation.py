"""Genoma v2 de 80 dimensiones con hash solo de estado heredable."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any

from neurodev_phase4.genome.representation import TypedGenome

from neurodev_phase5.genome.schema_v2 import FROZEN_SCHEMA_V2


@dataclass(frozen=True, slots=True)
class GenomeV2:
    genome_id: str
    lineage_id: str
    generation: int
    values: tuple[float, ...]
    parent_ids: tuple[str, ...] = ()
    birth_operation: str = "P5_FOUNDER"
    schema_version: str = "2.0.0"

    def __post_init__(self) -> None:
        if len(self.values) != 80:
            raise ValueError("GenomeSchema v2 requires exactly 80 values")
        if not all(math.isfinite(value) and -3.0 <= value <= 3.0 for value in self.values):
            raise ValueError("genome values must be finite and bounded in [-3, 3]")
        if self.schema_version != FROZEN_SCHEMA_V2.schema_version:
            raise ValueError("GenomeSchema v2 version mismatch")

    @property
    def genome_hash(self) -> str:
        payload = {
            "schema_version": self.schema_version,
            "values": self.values,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(canonical).hexdigest()

    @property
    def previous_values(self) -> tuple[float, ...]:
        return self.values[:64]

    @property
    def module_values(self) -> tuple[float, ...]:
        return self.values[64:72]

    @property
    def route_values(self) -> tuple[float, ...]:
        return self.values[72:80]

    def as_phase4(self) -> TypedGenome:
        return TypedGenome(
            self.genome_id,
            self.lineage_id,
            self.generation,
            self.previous_values,
            self.parent_ids,
            self.birth_operation,
            "1.0.0",
        )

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
    def from_dict(cls, payload: dict[str, Any]) -> GenomeV2:
        genome = cls(
            str(payload["genome_id"]),
            str(payload["lineage_id"]),
            int(payload["generation"]),
            tuple(float(value) for value in payload["values"]),
            tuple(str(value) for value in payload["parent_ids"]),
            str(payload["birth_operation"]),
            str(payload["schema_version"]),
        )
        if payload.get("genome_hash") not in {None, genome.genome_hash}:
            raise ValueError("GenomeV2 hash mismatch")
        return genome

    @classmethod
    def from_phase4(cls, genome: TypedGenome) -> GenomeV2:
        return cls(
            genome.genome_id,
            genome.lineage_id,
            genome.generation,
            genome.values + (0.0,) * 16,
            genome.parent_ids,
            "P4_ELITE_APPEND_NEUTRAL_P5",
        )


def neutral_genome_v2(genome_id: str = "p5-neutral", lineage_id: str = "p5-lineage") -> GenomeV2:
    return GenomeV2(genome_id, lineage_id, 0, (0.0,) * 80)
