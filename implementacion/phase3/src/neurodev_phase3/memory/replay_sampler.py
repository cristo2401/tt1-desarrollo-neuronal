"""Composición controlada current/replay, sin ejecutar pérdida ni actualización."""

from __future__ import annotations

import torch
from torch import Tensor

from neurodev_phase3.memory.replay_buffer import ReplayBuffer


def compose_replay_batch(
    current_observations: Tensor,
    current_labels: Tensor,
    replay: ReplayBuffer,
    replay_ratio: float,
) -> tuple[Tensor, Tensor, Tensor]:
    if not 0 <= replay_ratio <= 0.5:
        raise ValueError("replay ratio must remain in [0, 0.5]")
    batch_size = int(current_labels.shape[0])
    replay_count = min(len(replay.items), round(batch_size * replay_ratio))
    current_count = batch_size - replay_count
    current_x = current_observations[:current_count]
    current_y = current_labels[:current_count]
    if replay_count == 0:
        return current_x, current_y, torch.zeros(current_count, dtype=torch.bool)
    replay_x, replay_y = replay.sample(replay_count)
    replay_x = replay_x.to(device=current_x.device, dtype=current_x.dtype)
    replay_y = replay_y.to(device=current_y.device)
    observations = torch.cat((current_x, replay_x), dim=0)
    labels = torch.cat((current_y, replay_y), dim=0)
    replay_mask = torch.cat(
        (
            torch.zeros(current_count, dtype=torch.bool, device=labels.device),
            torch.ones(replay_count, dtype=torch.bool, device=labels.device),
        )
    )
    return observations, labels, replay_mask
