from __future__ import annotations

from neurodev_phase45.analysis import _factorial_interaction, _paired


def _row(condition: str, value: float) -> dict[str, object]:
    return {
        "source_seed": 1,
        "evaluation_seed": 2,
        "condition": condition,
        "metrics": {
            "scalar_control": value,
            "performance": value,
            "adaptation": value,
            "retention": value,
        },
    }


def test_paired_and_factorial_effects() -> None:
    rows = [
        _row("FULL_G20", 0.8),
        _row("DEV_G20_LEARN_NEUTRAL", 0.6),
        _row("DEV_NEUTRAL_LEARN_G20", 0.5),
        _row("NEUTRAL", 0.4),
    ]
    paired = _paired(rows, "FULL_G20", "NEUTRAL")
    interaction = _factorial_interaction(rows)
    assert abs(paired["scalar_control"]["mean"] - 0.4) < 1e-12
    assert abs(interaction["scalar_control"]["mean"] - 0.1) < 1e-12
