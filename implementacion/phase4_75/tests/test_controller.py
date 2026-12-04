from __future__ import annotations

from neurodev_phase475.controller import PruneSafetyCalibrator, wilson_lower


def _row(redundancy: float, safe: bool) -> dict[str, object]:
    context = [0.0] * 14
    context[7] = redundancy
    return {
        "action": "PRUNE",
        "context": context,
        "safe_prune": safe,
        "committed": safe,
        "invalid": False,
        "damage": 0.0,
    }


def test_calibrator_learns_separating_threshold() -> None:
    rows = [_row(0.98, True) for _ in range(60)] + [_row(0.02, False) for _ in range(60)]
    model = PruneSafetyCalibrator.fit(rows, maximum_damage=0.01)
    assert 0.02 < model.redundancy_threshold < 0.98
    assert model.balanced_accuracy == 1.0
    assert model.permits(1.0, 0.80)
    assert not model.permits(0.0, 0.80)


def test_wilson_is_conservative() -> None:
    assert 0.9 < wilson_lower(100, 100) < 1.0
    assert wilson_lower(0, 10) == 0.0
