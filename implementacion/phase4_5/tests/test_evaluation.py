from __future__ import annotations

import neurodev_phase4.evaluation.neural_lifetime as neural_lifetime

from neurodev_phase45.evaluation import (
    _transactional_call,
    make_scenario,
    nearest_static_width,
    static_parameters,
)


def test_scenario_common_random_numbers_ignore_condition() -> None:
    left = make_scenario(123, "fashion")
    right = make_scenario(123, "fashion")
    assert left == right
    assert make_scenario(124, "fashion") != left


def test_static_width_is_nearest_integer_match() -> None:
    target = 233_014
    width = nearest_static_width(784, 10, target)
    error = abs(static_parameters(784, 10, width) - target)
    assert error <= abs(static_parameters(784, 10, width - 1) - target)
    assert error <= abs(static_parameters(784, 10, width + 1) - target)


def test_transaction_rejects_function_violation(monkeypatch: object) -> None:
    original = neural_lifetime._grow

    def broken(*args: object, **kwargs: object) -> object:
        raise RuntimeError("genetic growth changed function by 1.2e-05")

    neural_lifetime._grow = broken  # type: ignore[assignment]

    class Runner:
        def __call__(self, organism: object, scenario: object) -> str:
            outcome = neural_lifetime._grow(None, None, None, None, 77, None, None, None, None)
            assert outcome is None
            return "completed"

    try:
        result, rejected = _transactional_call(Runner(), object(), make_scenario(1, "toy"))  # type: ignore[arg-type]
    finally:
        neural_lifetime._grow = original
    assert result == "completed"
    assert rejected == [
        {
            "step": 77,
            "reason": "FUNCTION_TOLERANCE_EXCEEDED",
            "attempted_function_delta": 1.2e-5,
            "rollback": True,
            "committed": False,
        }
    ]
