"""Archivo QD 2D observacional; no participa en reproducción."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from neurodev_phase4.evaluation.fitness import GenomeEvaluation


@dataclass(frozen=True, slots=True)
class QDCell:
    parameter_bin: int
    replay_bin: int
    genome_id: str
    quality: float
    generation: int
    descriptor: tuple[float, float]


class QDArchive:
    def __init__(self, bins: int = 3) -> None:
        if bins <= 0:
            raise ValueError("QD archive bins must be positive")
        self.bins = bins
        self.cells: dict[tuple[int, int], QDCell] = {}

    def update(self, evaluation: GenomeEvaluation) -> str:
        descriptor = evaluation.phenotype_mean
        key = (
            self._bin(descriptor.final_parameter_ratio),
            self._bin(descriptor.mean_replay_ratio / 0.5),
        )
        quality = evaluation.fitness.adaptation + evaluation.fitness.retention
        axes = (descriptor.final_parameter_ratio, descriptor.mean_replay_ratio)
        previous = self.cells.get(key)
        if previous is None:
            self.cells[key] = QDCell(
                *key, evaluation.genome_id, quality, evaluation.generation, axes
            )
            return "QD_CELL_CREATED"
        if quality > previous.quality:
            self.cells[key] = QDCell(
                *key, evaluation.genome_id, quality, evaluation.generation, axes
            )
            return "QD_CELL_REPLACED"
        return "QD_CELL_UNCHANGED"

    def _bin(self, value: float) -> int:
        return min(self.bins - 1, max(0, int(value * self.bins)))

    def state_dict(self) -> dict[str, Any]:
        return {
            "bins": self.bins,
            "cells": [
                {
                    "parameter_bin": cell.parameter_bin,
                    "replay_bin": cell.replay_bin,
                    "genome_id": cell.genome_id,
                    "quality": cell.quality,
                    "generation": cell.generation,
                    "descriptor": cell.descriptor,
                }
                for cell in self.cells.values()
            ],
        }

    @classmethod
    def from_state_dict(cls, payload: dict[str, Any]) -> QDArchive:
        archive = cls(int(payload["bins"]))
        for item in payload["cells"]:
            cell = QDCell(
                int(item["parameter_bin"]),
                int(item["replay_bin"]),
                str(item["genome_id"]),
                float(item["quality"]),
                int(item["generation"]),
                (
                    float(item["descriptor"][0]),
                    float(item["descriptor"][1]),
                ),
            )
            archive.cells[(cell.parameter_bin, cell.replay_bin)] = cell
        return archive
