import pytest
import torch

from neurodev.metrics.classification import ClassificationAccumulator, training_auc
from neurodev.metrics.continual import ContinualMatrix


def test_classification_accumulator() -> None:
    accumulator = ClassificationAccumulator(num_classes=3)
    logits = torch.tensor([[5.0, 0.0, 0.0], [0.0, 3.0, 1.0], [0.0, 2.0, 4.0]])
    targets = torch.tensor([0, 2, 2])
    accumulator.update(logits, targets, mean_loss=0.25)
    metrics = accumulator.compute()
    assert metrics["loss"] == pytest.approx(0.25)
    assert metrics["accuracy"] == pytest.approx(2 / 3)
    assert metrics["balanced_accuracy"] == pytest.approx(0.75)


def test_continual_metrics_from_complete_lower_triangle() -> None:
    matrix = ContinualMatrix(("t1", "t2", "t3"))
    matrix.record(trained_through="t1", evaluated_task="t1", accuracy=0.90)
    matrix.record(trained_through="t2", evaluated_task="t1", accuracy=0.80)
    matrix.record(trained_through="t2", evaluated_task="t2", accuracy=0.85)
    matrix.record(trained_through="t3", evaluated_task="t1", accuracy=0.70)
    matrix.record(trained_through="t3", evaluated_task="t2", accuracy=0.75)
    matrix.record(trained_through="t3", evaluated_task="t3", accuracy=0.80)
    assert matrix.final_average_accuracy() == pytest.approx(0.75)
    assert matrix.average_forgetting() == pytest.approx(0.15)


def test_training_auc_is_normalized_by_step_span() -> None:
    assert training_auc([(0, 0.0), (10, 1.0)]) == pytest.approx(0.5)

