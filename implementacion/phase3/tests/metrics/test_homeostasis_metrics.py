from neurodev_phase3.metrics.homeostasis import (
    budget_pressure,
    destructive_prune_rate,
    maturation_yield,
    oscillation_rate,
    rollback_rate,
    structural_volatility,
)


def test_homeostasis_metrics_known_values() -> None:
    assert structural_volatility((1.0, 2.0), 10) == 0.3
    assert maturation_yield(4, 3) == 0.75
    assert destructive_prune_rate(10, 1) == 0.1
    assert rollback_rate(5, 2) == 0.4
    assert budget_pressure(750_000, 1_500_000) == 0.5
    actions = (("WIDEN", "m1", 100), ("PRUNE_COMPACT", "m1", 200))
    assert oscillation_rate(actions, 500) == 0.5
