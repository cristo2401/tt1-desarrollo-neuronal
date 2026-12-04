from __future__ import annotations

from neurodev_phase47.discovery import build_transitions, coverage


def test_two_window_reward_and_signed_burden() -> None:
    context = {
        "plateau": 0.1,
        "forgetting": 0.0,
        "interference": 0.0,
        "novelty": 0.5,
        "age_fraction": 0.25,
        "parameter_pressure": 0.1,
        "compute_pressure": 0.1,
        "redundancy": 0.0,
        "recent_growth": 0.0,
        "acquisition_slope": 0.0,
        "retention_slope": 0.0,
    }
    outcome = {
        "committed": True,
        "invalid": False,
        "damage": 0.0,
        "parameter_delta": -150_000,
    }
    event = {
        "step": 30,
        "task": "t0",
        "action": "PRUNE",
        "valid_actions": ["NOOP", "PRUNE"],
        "context": context,
        "propensity": 0.5,
        "outcome": outcome,
    }
    recovery = {**event, "step": 60, "action": "NOOP", "propensity": 1.0}
    terms = {
        "opportunity_delta": 0.01,
        "retention_delta": 0.0,
        "adaptation_delta": 0.0,
    }
    reward_event = {"reward_terms": terms, "outcome": outcome}
    rows = build_transitions(
        life_key="life",
        family="har",
        detail={
            "action_events": [event, recovery],
            "reward_events": [reward_event, reward_event],
        },
        roles=["RANDOM_DECISION", "RECOVERY_NOOP"],
        input_features=1152,
        classes=6,
        tasks=3,
        hard_cap=1_500_000,
        reward_config={
            "short_horizon_weight": 0.35,
            "long_horizon_weight": 0.65,
            "opportunity_weight": 1.0,
            "retention_weight": 0.5,
            "adaptation_weight": 0.2,
            "retention_downside_weight": 1.0,
            "structural_burden_weight": 1.5,
            "damage_weight": 2.0,
        },
    )
    assert len(rows) == 1
    assert rows[0]["structural_burden"] < 0.0
    assert rows[0]["reward"] > rows[0]["long_progress"]


def test_coverage_is_explicit() -> None:
    rows = [
        {"action": action, "family": family, "reward": 0.0, "propensity": 0.25}
        for action in ("NOOP", "WIDEN", "ADD_BLOCK", "PRUNE")
        for family in ("a", "b")
    ]
    result = coverage(
        rows,
        {
            "minimum_transitions": 8,
            "minimum_by_action": {
                "NOOP": 2,
                "WIDEN": 2,
                "ADD_BLOCK": 2,
                "PRUNE": 2,
            },
            "minimum_domains_per_non_noop_action": 2,
        },
    )
    assert result["passed"] is True

