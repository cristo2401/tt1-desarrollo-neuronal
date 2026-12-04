from __future__ import annotations

import torch

from neurodev_phase3.memory.replay_buffer import ReplayBuffer
from neurodev_phase3.memory.replay_sampler import compose_replay_batch


def test_reservoir_replay_is_bounded_and_reproducible() -> None:
    first = ReplayBuffer(capacity=5, seed=18)
    second = ReplayBuffer(capacity=5, seed=18)
    observations = torch.arange(40, dtype=torch.float32).reshape(20, 2)
    labels = torch.arange(20) % 3
    first.add_batch(observations, labels, task_id="task")
    second.add_batch(observations, labels, task_id="task")
    assert len(first.items) == 5
    assert [item.label for item in first.items] == [item.label for item in second.items]
    assert all(
        torch.equal(a.observation, b.observation)
        for a, b in zip(first.items, second.items, strict=True)
    )


def test_replay_batch_has_expected_composition() -> None:
    replay = ReplayBuffer(capacity=10, seed=2)
    replay.add_batch(torch.full((10, 2), -1.0), torch.ones(10, dtype=torch.long))
    observations, labels, replay_mask = compose_replay_batch(
        torch.ones(10, 2), torch.zeros(10, dtype=torch.long), replay, 0.3
    )
    assert observations.shape[0] == 10
    assert labels.shape[0] == 10
    assert replay_mask.sum().item() == 3
    assert labels[replay_mask].eq(1).all()


def test_replay_state_preserves_next_sample() -> None:
    replay = ReplayBuffer(capacity=10, seed=4)
    replay.add_batch(torch.arange(20).reshape(10, 2).float(), torch.arange(10))
    restored = ReplayBuffer.from_state_dict(replay.state_dict())
    first_x, first_y = replay.sample(4)
    second_x, second_y = restored.sample(4)
    assert torch.equal(first_x, second_x)
    assert torch.equal(first_y, second_y)
