"""Reservoir buffer pequeño, CPU y serializable."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor


@dataclass(frozen=True, slots=True)
class ReplayItem:
    observation: Tensor
    label: int
    task_id: str | None
    group_id: int | None


class ReplayBuffer:
    def __init__(self, capacity: int = 500, seed: int = 0) -> None:
        if capacity <= 0:
            raise ValueError("replay capacity must be positive")
        self.capacity = capacity
        self.seed = seed
        self.seen = 0
        self.items: list[ReplayItem] = []
        self._rng = random.Random(seed)

    def add_batch(
        self,
        observations: Tensor,
        labels: Tensor,
        *,
        task_id: str | None = None,
        group_ids: Tensor | None = None,
    ) -> None:
        if observations.shape[0] != labels.shape[0]:
            raise ValueError("replay observations and labels have different batch sizes")
        if group_ids is not None and group_ids.shape[0] != labels.shape[0]:
            raise ValueError("replay group IDs have a different batch size")
        for index in range(labels.shape[0]):
            group_id = int(group_ids[index]) if group_ids is not None else None
            self.add(
                ReplayItem(
                    observation=observations[index].detach().cpu().clone(),
                    label=int(labels[index]),
                    task_id=task_id,
                    group_id=group_id,
                )
            )

    def add(self, item: ReplayItem) -> None:
        self.seen += 1
        if len(self.items) < self.capacity:
            self.items.append(item)
            return
        replacement = self._rng.randrange(self.seen)
        if replacement < self.capacity:
            self.items[replacement] = item

    def sample(self, count: int) -> tuple[Tensor, Tensor]:
        if count < 0:
            raise ValueError("replay sample count cannot be negative")
        if count == 0:
            return torch.empty((0,)), torch.empty((0,), dtype=torch.long)
        if count > len(self.items):
            raise ValueError("replay sample exceeds current buffer size")
        selected = self._rng.sample(range(len(self.items)), count)
        observations = torch.stack([self.items[index].observation for index in selected])
        labels = torch.tensor([self.items[index].label for index in selected], dtype=torch.long)
        return observations, labels

    def state_dict(self) -> dict[str, Any]:
        return {
            "capacity": self.capacity,
            "seed": self.seed,
            "seen": self.seen,
            "rng_state": self._rng.getstate(),
            "items": [
                {
                    "observation": item.observation,
                    "label": item.label,
                    "task_id": item.task_id,
                    "group_id": item.group_id,
                }
                for item in self.items
            ],
        }

    @classmethod
    def from_state_dict(cls, payload: dict[str, Any]) -> ReplayBuffer:
        buffer = cls(capacity=int(payload["capacity"]), seed=int(payload["seed"]))
        buffer.seen = int(payload["seen"])
        buffer.items = [ReplayItem(**item) for item in payload["items"]]
        buffer._rng.setstate(payload["rng_state"])
        return buffer
