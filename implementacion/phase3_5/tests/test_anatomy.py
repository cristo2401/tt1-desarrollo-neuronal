from __future__ import annotations

from neurodev_phase35.models.anatomy import (
    ArchitectureSpec,
    build_model,
    closest_compute_spec,
    model_spec,
)


def test_parameter_accounting_matches_pytorch() -> None:
    spec = ArchitectureSpec(3072, 128, 10, 2)
    model = build_model(spec)
    assert sum(parameter.numel() for parameter in model.parameters()) == spec.parameters
    assert model_spec(model) == spec


def test_ladder_reaches_millions_below_cap() -> None:
    initial = ArchitectureSpec(3072, 16, 10)
    final = ArchitectureSpec(3072, 1024, 10, 2)
    assert initial.parameters < 50_000
    assert 7_000_000 < final.parameters < 8_000_000


def test_compute_match_is_nearest_feasible_candidate() -> None:
    target = ArchitectureSpec(3072, 160, 10).forward_macs_per_example
    result = closest_compute_spec(
        target_macs_per_step=target,
        input_features=3072,
        classes=10,
        minimum_width=16,
        maximum_width=256,
        maximum_blocks=0,
        hard_parameter_cap=8_000_000,
    )
    assert result.width == 160
    assert result.residual_blocks == 0
