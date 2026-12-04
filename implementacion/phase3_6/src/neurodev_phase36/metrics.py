"""Métricas de clasificación, memoria y reaprendizaje."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import pairwise

import torch
from torch import Tensor


@dataclass(frozen=True, slots=True)
class Evaluation:
    loss: float
    accuracy: float
    balanced_accuracy: float
    macro_f1: float
    examples: int

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class MemoryMetrics:
    final_average: float
    forgetting: float
    backward_transfer: float
    forward_transfer: float
    diagonal_average: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def classification_metrics(
    predictions: Tensor, targets: Tensor, classes: int
) -> tuple[float, float, float]:
    encoded = targets.to(torch.int64) * classes + predictions.to(torch.int64)
    confusion = torch.bincount(encoded, minlength=classes * classes).reshape(classes, classes)
    true_positive = confusion.diag().to(torch.float64)
    support = confusion.sum(dim=1).to(torch.float64)
    predicted = confusion.sum(dim=0).to(torch.float64)
    recall = true_positive / support.clamp_min(1)
    precision = true_positive / predicted.clamp_min(1)
    f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-12)
    present = support > 0
    accuracy = float(true_positive.sum().item() / max(1, int(confusion.sum().item())))
    return accuracy, float(recall[present].mean().item()), float(f1[present].mean().item())


def memory_metrics(matrix: list[list[float]], random_baseline: float) -> MemoryMetrics:
    tasks = len(matrix)
    if tasks < 2 or any(len(row) != tasks for row in matrix):
        raise ValueError("memory matrix must be square")
    diagonal = [matrix[index][index] for index in range(tasks)]
    final = matrix[-1]
    forgetting = sum(
        max(matrix[row][task] for row in range(task, tasks)) - final[task]
        for task in range(tasks - 1)
    ) / (tasks - 1)
    backward = sum(final[task] - diagonal[task] for task in range(tasks - 1)) / (tasks - 1)
    forward = sum(matrix[task - 1][task] - random_baseline for task in range(1, tasks)) / (
        tasks - 1
    )
    return MemoryMetrics(
        sum(final) / tasks,
        forgetting,
        backward,
        forward,
        sum(diagonal) / tasks,
    )


def trapezoid_auc(points: list[tuple[int, float]], total_steps: int) -> float:
    if not points or total_steps <= 0:
        return 0.0
    area = 0.0
    for (before_step, before), (after_step, after) in pairwise(points):
        area += (after_step - before_step) * (before + after) / 2
    return area / total_steps
