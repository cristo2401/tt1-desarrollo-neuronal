from __future__ import annotations

from typing import Any

from neurodev_phase486.controller import ControllerGenome


def _row(family: str, condition: str, score: float, steps: int, seed: int) -> dict[str, Any]:
    return {
        "family": family,
        "condition": condition,
        "source_seed": 1,
        "evaluation_seed": seed,
        "metrics": {"scalar_control": score},
        "detail": {"parameter_steps": steps},
    }


def test_cost_aware_route_and_unseen_transfer() -> None:
    rows: list[dict[str, Any]] = []
    for family in ("a", "b"):
        for seed in range(6):
            rows.extend(
                (
                    _row(family, "BASE_G", 0.50, 100, seed),
                    _row(family, "FAST_G", 0.501, 70, seed),
                    _row(family, "BASE_N", 0.49, 100, seed),
                    _row(family, "FAST_N", 0.491, 70, seed),
                )
            )
    families = {
        name: {"input_features": 10, "classes": 2, "task_groups": 2}
        for name in ("a", "b", "unseen")
    }
    config = {
        "baseline_candidate": "P475",
        "candidates_g20": {"P485_FINAL": "FAST_G", "P475": "BASE_G"},
        "candidates_neutral": {"P485_FINAL": "FAST_N", "P475": "BASE_N"},
        "dual_parameter_steps_weight": 0.02,
        "uncertainty_beta": 0.25,
        "minimum_risk_adjusted_gain": 0.0001,
        "descriptor_temperature": 0.35,
        "minimum_transfer_effective_families": 1.5,
        "unknown_family_fallback": "P475",
    }
    selector = ControllerGenome.fit(rows, families, config, ["a", "b", "unseen"])
    assert selector.route("a", "g20_learning").candidate == "P485_FINAL"
    transfer = selector.route("unseen", "g20_learning")
    assert transfer.candidate == "P485_FINAL"
    assert not transfer.development_seen
    restored = ControllerGenome.from_dict(selector.audit_dict())
    assert restored.route("unseen", "g20_learning") == transfer


def test_weak_candidate_falls_back() -> None:
    rows: list[dict[str, Any]] = []
    for seed in range(4):
        rows.extend(
            (
                _row("a", "BASE", 0.5, 100, seed),
                _row("a", "CAND", 0.49, 120, seed),
            )
        )
    families = {"a": {"input_features": 10, "classes": 2, "task_groups": 2}}
    config = {
        "baseline_candidate": "P475",
        "candidates_g20": {"P485_FINAL": "CAND", "P475": "BASE"},
        "candidates_neutral": {"P485_FINAL": "CAND", "P475": "BASE"},
        "dual_parameter_steps_weight": 0.02,
        "uncertainty_beta": 0.25,
        "minimum_risk_adjusted_gain": 0.0001,
        "descriptor_temperature": 0.35,
        "minimum_transfer_effective_families": 1.5,
        "unknown_family_fallback": "P475",
    }
    selector = ControllerGenome.fit(rows, families, config, ["a"])
    assert selector.route("a", "g20_learning").candidate == "P475"
