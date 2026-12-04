"""Métricas CL calculadas sin mezclar protocolos."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ContinualMetrics:
    final_accuracy: float
    forgetting: float
    backward_transfer: float
    forward_transfer: float
    adaptation_auc: float


def continual_metrics(
    accuracy: tuple[tuple[float, ...], ...],
    random_baselines: tuple[float, ...],
    adaptation_curves: tuple[tuple[float, ...], ...],
) -> ContinualMetrics:
    tasks = len(accuracy)
    if tasks < 2 or any(len(row) != tasks for row in accuracy):
        raise ValueError("accuracy matrix must be square with at least two tasks")
    if len(random_baselines) != tasks or len(adaptation_curves) != tasks:
        raise ValueError("continual metric inputs disagree on task count")
    final_accuracy = sum(accuracy[-1]) / tasks
    forgetting = sum(
        max(accuracy[index][task] for index in range(task, tasks - 1))
        - accuracy[-1][task]
        for task in range(tasks - 1)
    ) / (tasks - 1)
    backward = sum(
        accuracy[-1][task] - accuracy[task][task] for task in range(tasks - 1)
    ) / (tasks - 1)
    forward = sum(
        accuracy[task - 1][task] - random_baselines[task]
        for task in range(1, tasks)
    ) / (tasks - 1)
    curves = [sum(curve) / len(curve) for curve in adaptation_curves if curve]
    if len(curves) != tasks:
        raise ValueError("every task needs a non-empty adaptation curve")
    return ContinualMetrics(
        final_accuracy,
        forgetting,
        backward,
        forward,
        sum(curves) / len(curves),
    )
