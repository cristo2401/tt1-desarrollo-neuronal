from __future__ import annotations

import gzip
import struct
from pathlib import Path

import numpy as np
from neurodev_phase4.evaluation.task_families import TaskPartition

from neurodev_phase486.data import IDXTrainReserved


def test_idx_train_reserved_never_needs_test(tmp_path: Path) -> None:
    images = np.arange(20 * 2 * 2, dtype=np.uint8).reshape(20, 2, 2)
    labels = np.repeat(np.arange(10, dtype=np.uint8), 2)
    image_path = tmp_path / "images.gz"
    label_path = tmp_path / "labels.gz"
    with gzip.open(image_path, "wb") as handle:
        handle.write(struct.pack(">IIII", 2051, 20, 2, 2) + images.tobytes())
    with gzip.open(label_path, "wb") as handle:
        handle.write(struct.pack(">II", 2049, 20) + labels.tobytes())
    data = IDXTrainReserved(image_path, label_path, name="toy", split_seed=4)
    tasks = data.tasks(TaskPartition.META, 8)
    assert len(tasks) == 5
    assert sum(len(task.train_y) + len(task.evaluate_y) for task in tasks) == 20
    assert data.evidence["official_test_loaded"] is False
