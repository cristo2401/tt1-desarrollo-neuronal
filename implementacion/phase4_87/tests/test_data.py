from __future__ import annotations

from pathlib import Path

import numpy as np
from neurodev_phase4.evaluation.task_families import TaskPartition

from neurodev_phase487.data import CIFAR10TrainReserved


def test_cifar_train_only_contract(tmp_path: Path) -> None:
    for batch in range(1, 6):
        labels = np.tile(np.arange(10, dtype=np.uint8), 2)
        pixels = np.zeros((20, 3072), dtype=np.uint8)
        np.column_stack((labels, pixels)).tofile(tmp_path / f"data_batch_{batch}.bin")
    data = CIFAR10TrainReserved(tmp_path, split_seed=3)
    tasks = data.tasks(TaskPartition.META, 7)
    assert len(tasks) == 5
    assert sum(len(task.train_y) + len(task.evaluate_y) for task in tasks) == 100
    assert data.evidence["official_test_loaded"] is False
