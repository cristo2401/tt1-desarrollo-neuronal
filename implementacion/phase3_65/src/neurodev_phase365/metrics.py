"""Métricas comparables entre familias y métricas de memoria continua."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import Tensor


@dataclass(frozen=True, slots=True)
class Evaluation:
    loss: float
    accuracy: float
    balanced_accuracy: float
    examples: int

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def summarize_predictions(logits: Tensor, targets: Tensor, loss: float, classes: int) -> Evaluation:
    predictions = logits.argmax(dim=1)
    accuracy = float((predictions == targets).to(torch.float32).mean().item())
    recalls: list[float] = []
    for label in range(classes):
        mask = targets == label
        if bool(mask.any()):
            recalls.append(float((predictions[mask] == label).to(torch.float32).mean().item()))
    balanced = sum(recalls) / len(recalls) if recalls else 0.0
    return Evaluation(loss, accuracy, balanced, len(targets))


def memory_summary(matrix: list[list[float]], chances: list[float]) -> dict[str, float]:
    if not matrix:
        return {}
    diagonal = [matrix[index][index] for index in range(len(matrix))]
    final = matrix[-1]
    forgetting = [max(0.0, diagonal[index] - final[index]) for index in range(len(final) - 1)]
    relative = [final[index] / max(diagonal[index], 1e-12) for index in range(len(final))]
    normalized = [
        (final[index] - chances[index]) / max(diagonal[index] - chances[index], 1e-12)
        for index in range(len(final))
    ]
    backward = [final[index] - diagonal[index] for index in range(len(final) - 1)]
    return {
        "final_average": sum(final) / len(final),
        "average_forgetting": sum(forgetting) / max(len(forgetting), 1),
        "average_backward_transfer": sum(backward) / max(len(backward), 1),
        "average_relative_retention": sum(relative) / len(relative),
        "average_chance_normalized_retention": sum(normalized) / len(normalized),
    }
