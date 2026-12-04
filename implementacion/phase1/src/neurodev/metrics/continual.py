"""Matriz a(i,j), accuracy final y olvido promedio."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(slots=True)
class ContinualMatrix:
    task_ids: tuple[str, ...]
    _values: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if len(self.task_ids) < 2 or len(self.task_ids) != len(set(self.task_ids)):
            raise ValueError("continual metrics require at least two uniquely named tasks")
        count = len(self.task_ids)
        self._values = np.full((count, count), np.nan, dtype=np.float64)

    def record(self, *, trained_through: str, evaluated_task: str, accuracy: float) -> None:
        row = self.task_ids.index(trained_through)
        column = self.task_ids.index(evaluated_task)
        if column > row:
            raise ValueError("future tasks must not be evaluated in the canonical lower triangle")
        if not 0.0 <= accuracy <= 1.0:
            raise ValueError("accuracy must be in [0, 1]")
        self._values[row, column] = accuracy

    @property
    def values(self) -> np.ndarray:
        return self._values.copy()

    def validate_complete(self) -> None:
        for row in range(len(self.task_ids)):
            if np.isnan(self._values[row, : row + 1]).any():
                raise ValueError(f"continual row {row} is incomplete")

    def final_average_accuracy(self) -> float:
        self.validate_complete()
        return float(np.mean(self._values[-1, :]))

    def average_forgetting(self) -> float:
        self.validate_complete()
        final_row = len(self.task_ids) - 1
        forgetting: list[float] = []
        for task_index in range(final_row):
            previous_best = float(np.nanmax(self._values[task_index:final_row, task_index]))
            forgetting.append(previous_best - float(self._values[final_row, task_index]))
        return float(np.mean(forgetting))

    def to_records(self) -> list[dict[str, str | float]]:
        records: list[dict[str, str | float]] = []
        for row, trained_through in enumerate(self.task_ids):
            for column, evaluated_task in enumerate(self.task_ids[: row + 1]):
                value = self._values[row, column]
                if not np.isnan(value):
                    records.append(
                        {
                            "trained_through_task": trained_through,
                            "evaluated_task": evaluated_task,
                            "accuracy": float(value),
                        }
                    )
        return records

