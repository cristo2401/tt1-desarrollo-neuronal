"""Tareas deterministas para variar demanda de capacidad durante una vida entrenada."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

import torch
from torch import Tensor


class SyntheticTask(StrEnum):
    SIMPLE_LINEAR = "SIMPLE_LINEAR"
    XOR = "XOR"
    SPIRAL = "SPIRAL"
    NOISY_SHIFT = "NOISY_SHIFT"
    RETURN_TO_SIMPLE = "RETURN_TO_SIMPLE"


@dataclass(frozen=True, slots=True)
class SyntheticBatch:
    task: SyntheticTask
    observations: Tensor
    targets: Tensor


def generate_task(task: SyntheticTask, examples: int, seed: int) -> SyntheticBatch:
    if examples <= 0:
        raise ValueError("synthetic task must contain examples")
    generator = torch.Generator().manual_seed(seed)
    if task in {SyntheticTask.SIMPLE_LINEAR, SyntheticTask.RETURN_TO_SIMPLE}:
        observations = torch.randn(examples, 2, generator=generator)
        shift = 0.25 if task is SyntheticTask.RETURN_TO_SIMPLE else 0.0
        targets = ((observations[:, 0] + observations[:, 1] + shift) > 0).long()
    elif task is SyntheticTask.XOR:
        observations = torch.rand(examples, 2, generator=generator) * 2 - 1
        targets = ((observations[:, 0] > 0) != (observations[:, 1] > 0)).long()
    elif task is SyntheticTask.SPIRAL:
        radius = torch.rand(examples, generator=generator)
        labels = torch.arange(examples) % 2
        angle = radius * 4 * math.pi + labels * math.pi
        noise = torch.randn(examples, 2, generator=generator) * 0.03
        observations = torch.stack((radius * torch.cos(angle), radius * torch.sin(angle)), 1)
        observations = observations + noise
        targets = labels.long()
    else:
        observations = torch.randn(examples, 2, generator=generator) + 1.5
        clean = (observations[:, 0] - observations[:, 1] > 0).long()
        flips = torch.rand(examples, generator=generator) < 0.2
        targets = torch.where(flips, 1 - clean, clean)
    return SyntheticBatch(task, observations, targets)


def synthetic_lifetime(examples_per_task: int, seed: int) -> tuple[SyntheticBatch, ...]:
    order = (
        SyntheticTask.SIMPLE_LINEAR,
        SyntheticTask.XOR,
        SyntheticTask.SPIRAL,
        SyntheticTask.NOISY_SHIFT,
        SyntheticTask.RETURN_TO_SIMPLE,
    )
    return tuple(
        generate_task(task, examples_per_task, seed + index) for index, task in enumerate(order)
    )
