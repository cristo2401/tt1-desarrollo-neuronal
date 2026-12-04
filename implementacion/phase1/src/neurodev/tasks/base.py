"""Contratos de datos que no fuerzan un loop universal entre supervised y RL."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from torch.utils.data import Dataset


@dataclass(frozen=True, slots=True)
class TaskDatasets:
    task_id: str
    train: Dataset[tuple[object, object]]
    validation: Dataset[tuple[object, object]]


class TaskRepository(Protocol):
    @property
    def dataset_hash(self) -> str: ...

    def dataset(
        self, split: str, class_pair: tuple[int, int] | None = None
    ) -> Dataset[object]: ...
