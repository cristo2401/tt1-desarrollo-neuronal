from __future__ import annotations

import pytest

from neurodev_phase5.metrics.continual import continual_metrics
from neurodev_phase5.metrics.specialization import specialization_score


def test_continual_metrics_keep_forgetting_and_transfer_separate() -> None:
    matrix = ((0.8, 0.1), (0.7, 0.9))
    metrics = continual_metrics(matrix, (0.5, 0.2), ((0.4, 0.8), (0.5, 0.9)))
    assert metrics.final_accuracy == pytest.approx(0.8)
    assert metrics.forgetting == pytest.approx(0.1)
    assert metrics.backward_transfer == pytest.approx(-0.1)
    assert metrics.forward_transfer == pytest.approx(-0.1)


def test_specialization_score_distinguishes_specialist_from_generalist() -> None:
    assert specialization_score((1.0, 0.0, 0.0)) > 0.99
    assert specialization_score((1.0, 1.0, 1.0)) == pytest.approx(0.0)
