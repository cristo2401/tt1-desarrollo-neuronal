"""Registro genealógico sin referencias a estado somático."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from neurodev_phase4.genome.representation import TypedGenome


@dataclass(frozen=True, slots=True)
class LineageRecord:
    genome_id: str
    genome_hash: str
    lineage_id: str
    generation: int
    parent_ids: tuple[str, ...]
    birth_operation: str
    origin_island: str


class Genealogy:
    def __init__(self) -> None:
        self.records: dict[str, LineageRecord] = {}
        self.extinction_events: list[tuple[int, str]] = []

    def register(self, genome: TypedGenome, island_id: str) -> LineageRecord:
        if genome.genome_id in self.records:
            raise ValueError("genome ID already exists in genealogy")
        missing = set(genome.parent_ids) - set(self.records)
        if missing:
            raise ValueError(f"unknown parent IDs: {sorted(missing)}")
        record = LineageRecord(
            genome.genome_id,
            genome.genome_hash,
            genome.lineage_id,
            genome.generation,
            genome.parent_ids,
            genome.birth_operation,
            island_id,
        )
        self.records[genome.genome_id] = record
        return record

    def ancestors(self, genome_id: str) -> tuple[str, ...]:
        pending = list(self.records[genome_id].parent_ids)
        ordered: list[str] = []
        seen: set[str] = set()
        while pending:
            parent = pending.pop(0)
            if parent in seen:
                continue
            seen.add(parent)
            ordered.append(parent)
            pending.extend(self.records[parent].parent_ids)
        return tuple(ordered)

    def record_extinctions(
        self, generation: int, previous_lineages: set[str], active_lineages: set[str]
    ) -> None:
        self.extinction_events.extend(
            (generation, lineage)
            for lineage in sorted(previous_lineages - active_lineages)
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "records": [
                {
                    "genome_id": record.genome_id,
                    "genome_hash": record.genome_hash,
                    "lineage_id": record.lineage_id,
                    "generation": record.generation,
                    "parent_ids": record.parent_ids,
                    "birth_operation": record.birth_operation,
                    "origin_island": record.origin_island,
                }
                for record in self.records.values()
            ],
            "extinction_events": self.extinction_events,
        }

    @classmethod
    def from_state_dict(cls, payload: dict[str, Any]) -> Genealogy:
        genealogy = cls()
        for item in payload["records"]:
            record = LineageRecord(
                genome_id=str(item["genome_id"]),
                genome_hash=str(item["genome_hash"]),
                lineage_id=str(item["lineage_id"]),
                generation=int(item["generation"]),
                parent_ids=tuple(str(value) for value in item["parent_ids"]),
                birth_operation=str(item["birth_operation"]),
                origin_island=str(item["origin_island"]),
            )
            genealogy.records[record.genome_id] = record
        genealogy.extinction_events = [
            (int(generation), str(lineage))
            for generation, lineage in payload["extinction_events"]
        ]
        return genealogy
