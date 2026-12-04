"""Carga explícita de dominios de ajuste y evaluación retenida."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

from neurodev_phase4.evaluation.neural_data import FashionEvolutionData, NeuralTask
from neurodev_phase4.evaluation.task_families import TaskPartition
from neurodev_phase45.data import MultidomainTasks


class TaskData(Protocol):
    @property
    def evidence(self) -> dict[str, str | bool]: ...

    def tasks(
        self,
        partition: TaskPartition,
        order_seed: int,
        *,
        allow_test: bool = False,
    ) -> tuple[NeuralTask, ...]: ...


def load_fashion(phase4_root: Path, phase4_config: dict[str, Any]) -> FashionEvolutionData:
    raw = phase4_config["data"]
    return FashionEvolutionData(
        (phase4_root / str(raw["data_dir"])).resolve(),
        (phase4_root / str(raw["split_manifest"])).resolve(),
        tuple(_pair(item) for item in raw["evo_pairs"]),
        tuple(_pair(item) for item in raw["meta_pairs"]),
    )


def load_multidomain(root: Path, family: str, groups: int) -> MultidomainTasks:
    return MultidomainTasks(root / family / "manifest.json", groups)


def _pair(values: object) -> tuple[int, int]:
    if not isinstance(values, (list, tuple)) or len(values) != 2:
        raise ValueError("class pair must contain two labels")
    return int(values[0]), int(values[1])

