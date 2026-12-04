"""Métricas acumulables sin depender de scikit-learn."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import pairwise

import torch
from torch import Tensor


@dataclass(slots=True)
class ClassificationAccumulator:
    num_classes: int
    loss_sum: float = 0.0
    sample_count: int = 0
    confusion: Tensor = field(init=False)

    def __post_init__(self) -> None:
        if self.num_classes <= 1:
            raise ValueError("classification requires at least two classes")
        self.confusion = torch.zeros(
            (self.num_classes, self.num_classes), dtype=torch.int64, device="cpu"
        )

    def update(self, logits: Tensor, targets: Tensor, *, mean_loss: float) -> None:
        if logits.ndim != 2 or logits.shape[1] != self.num_classes:
            raise ValueError("logit shape does not match num_classes")
        if targets.ndim != 1 or targets.shape[0] != logits.shape[0]:
            raise ValueError("target shape does not match logits")
        batch_size = targets.shape[0]
        predictions = logits.argmax(dim=1).detach().to(device="cpu", dtype=torch.int64)
        expected = targets.detach().to(device="cpu", dtype=torch.int64)
        if expected.numel() and (expected.min() < 0 or expected.max() >= self.num_classes):
            raise ValueError("targets are out of range")
        flattened = expected * self.num_classes + predictions
        counts = torch.bincount(flattened, minlength=self.num_classes**2)
        self.confusion += counts.reshape(self.num_classes, self.num_classes)
        self.loss_sum += float(mean_loss) * batch_size
        self.sample_count += batch_size

    def compute(self) -> dict[str, float]:
        if self.sample_count == 0:
            raise ValueError("cannot compute classification metrics without samples")
        correct = int(self.confusion.diag().sum())
        support = self.confusion.sum(dim=1)
        represented = support > 0
        recalls = self.confusion.diag()[represented].to(torch.float64) / support[represented]
        return {
            "loss": self.loss_sum / self.sample_count,
            "accuracy": correct / self.sample_count,
            "balanced_accuracy": float(recalls.mean()),
        }


def steps_to_threshold(history: list[tuple[int, float]], threshold: float) -> int | None:
    for step, value in sorted(history):
        if value >= threshold:
            return step
    return None


def training_auc(history: list[tuple[int, float]]) -> float:
    if len(history) < 2:
        raise ValueError("training AUC requires at least two observations")
    ordered = sorted(history)
    area = 0.0
    for (left_step, left_value), (right_step, right_value) in pairwise(ordered):
        area += (right_step - left_step) * (left_value + right_value) / 2.0
    span = ordered[-1][0] - ordered[0][0]
    if span <= 0:
        raise ValueError("training AUC step coordinates must be distinct")
    return area / span
