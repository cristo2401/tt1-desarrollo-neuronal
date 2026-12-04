"""Metadata de Progressive Networks, explícitamente task-aware."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ProgressiveColumn:
    task_id: str
    parameters: int
    frozen: bool


class ProgressiveTaskAware:
    task_id_required = True

    def __init__(self) -> None:
        self.columns: list[ProgressiveColumn] = []

    def add_task(self, task_id: str, parameters: int) -> ProgressiveColumn:
        if not task_id or parameters <= 0:
            raise ValueError("progressive column requires task ID and parameters")
        if any(column.task_id == task_id for column in self.columns):
            raise ValueError("duplicate progressive task column")
        column = ProgressiveColumn(task_id, parameters, False)
        self.columns.append(column)
        return column

    def select(self, task_id: str | None) -> ProgressiveColumn:
        if task_id is None:
            raise ValueError("Progressive baseline requires task ID")
        return next(column for column in self.columns if column.task_id == task_id)

    @property
    def total_parameters(self) -> int:
        return sum(column.parameters for column in self.columns)
