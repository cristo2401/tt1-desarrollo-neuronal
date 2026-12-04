from __future__ import annotations

from pathlib import Path

import numpy as np
from neurodev_phase4.evaluation.task_families import TaskPartition

from neurodev_phase485.data import KMNISTTrainReserved


def test_kmnist_loader_uses_only_passed_train_files(tmp_path: Path) -> None:
    images = np.arange(40 * 4, dtype=np.uint8).reshape(40, 2, 2)
    labels = np.repeat(np.arange(10), 4)
    image_path = tmp_path / "train_images.npz"
    label_path = tmp_path / "train_labels.npz"
    np.savez(image_path, images)
    np.savez(label_path, labels)
    data = KMNISTTrainReserved(image_path, label_path, split_seed=4)
    tasks = data.tasks(TaskPartition.EVO, 1)
    assert len(tasks) == 5
    assert all(task.train_x.shape[1] == 4 for task in tasks)
    assert data.evidence["official_test_loaded"] is False
