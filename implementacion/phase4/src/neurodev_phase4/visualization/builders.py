"""Datos autosuficientes para genealogía, QD y curvas generacionales."""

from __future__ import annotations

from typing import Any

from neurodev_phase4.evolution.archive import QDArchive
from neurodev_phase4.evolution.engine import GenerationRecord
from neurodev_phase4.lineage.genealogy import Genealogy


def genealogy_graph(genealogy: Genealogy) -> dict[str, object]:
    extinction_by_lineage = {
        lineage_id: generation
        for generation, lineage_id in genealogy.extinction_events
    }
    nodes = [
        {
            "id": record.genome_id,
            "lineage_id": record.lineage_id,
            "generation": record.generation,
            "island_id": record.origin_island,
            "operation": record.birth_operation,
            "extinct_generation": extinction_by_lineage.get(record.lineage_id),
        }
        for record in sorted(
            genealogy.records.values(), key=lambda item: (item.generation, item.genome_id)
        )
    ]
    edges = [
        {"source": parent_id, "target": record.genome_id}
        for record in genealogy.records.values()
        for parent_id in record.parent_ids
    ]
    return {"nodes": nodes, "edges": edges}


def qd_grid(archive: QDArchive) -> dict[str, object]:
    cells: list[dict[str, Any]] = []
    for coordinates, entry in sorted(archive.cells.items()):
        cells.append(
            {
                "x_bin": coordinates[0],
                "y_bin": coordinates[1],
                "genome_id": entry.genome_id,
                "quality": entry.quality,
                "generation": entry.generation,
                "descriptor": entry.descriptor,
            }
        )
    return {"shape": [archive.bins, archive.bins], "cells": cells}


def generation_curves(records: tuple[GenerationRecord, ...]) -> dict[str, object]:
    return {
        "generation": [record.generation for record in records],
        "best_control": [record.best_scalar for record in records],
        "median_control": [record.median_scalar for record in records],
        "genotype_diversity": [record.genotype_diversity for record in records],
        "phenotype_diversity": [record.phenotype_diversity for record in records],
        "effective_lineages": [record.effective_lineages for record in records],
        "viability": [record.viable_fraction for record in records],
        "qd_cells": [record.qd_cells for record in records],
    }
