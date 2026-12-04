from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader

from neurodev_phase5sol.arena import ArenaSplit, PrimitiveArena
from neurodev_phase5sol.baselines import (
    ArenaInputSpec,
    StaticArenaBaseline,
    T1ShamRecycler,
)
from neurodev_phase5sol.model import CompatibilityRecycler
from neurodev_phase5sol.pilot import (
    PilotCondition,
    arena_features,
    build_pilot_model,
)
from neurodev_phase5sol.primitives import (
    PrimitiveLayout,
    PrimitiveRole,
    PrimitiveSource,
    primitive_batch,
)
from neurodev_phase5sol.resource_match import (
    ResourceProfile,
    load_discovery_resource_grid,
    load_resource_grid,
    load_v12_r2_resource_grid,
    match_static_controls,
    profile_module,
    recycler_attention_supplement,
    v12_arena_functional_supplement,
)

CONFIG = Path(__file__).parents[1] / "configs" / "discovery.json"
CONFIG_R2 = Path(__file__).parents[1] / "configs" / "resource_grid_v12_r2.json"


def _spec() -> ArenaInputSpec:
    arena = PrimitiveArena(samples_per_program=4)
    sample = arena.dataset(ArenaSplit.TRAIN_DISCOVERY)[0]
    return ArenaInputSpec.from_sample(sample)


def test_profiler_matches_static_symbolic_parameters_and_macs() -> None:
    spec = _spec()
    model = StaticArenaBaseline(spec, width=192, depth=3)
    first = profile_module(model, (spec.dummy_batch(5),), batch_size=5)
    second = profile_module(model, (spec.dummy_batch(5),), batch_size=5)
    assert first == second
    assert first.allocated_parameters == model.analytic_parameter_count
    assert first.trainable_parameters == first.allocated_parameters
    assert first.forward_macs_per_step == model.analytic_forward_macs(5)
    assert first.differentiable_forward_macs_per_step == first.forward_macs_per_step
    assert first.training_macs_per_step == 3 * first.forward_macs_per_step


def test_t1_sham_preserves_t2_forward_compute_but_not_backward_claim() -> None:
    primitives = primitive_batch(
        torch.randn(2, 8, 48),
        role=PrimitiveRole.PHENOTYPE,
        layout=PrimitiveLayout.SET,
        source_type=PrimitiveSource.LANGUAGE,
    )
    t2 = CompatibilityRecycler(dimension=48, heads=4, iterations=2)
    t1_sham = T1ShamRecycler(
        CompatibilityRecycler(dimension=48, heads=4, iterations=1)
    )
    t2_supplement = recycler_attention_supplement(
        batch_size=2, token_count=8, dimension=48, forward_iterations=2
    )
    sham_supplement = recycler_attention_supplement(
        batch_size=2,
        token_count=8,
        dimension=48,
        forward_iterations=2,
        differentiable_iterations=1,
    )
    t2_profile = profile_module(
        t2, (primitives,), batch_size=2, supplement=t2_supplement
    )
    sham_profile = profile_module(
        t1_sham, (primitives,), batch_size=2, supplement=sham_supplement
    )
    assert sham_profile.allocated_parameters == t2_profile.allocated_parameters
    assert sham_profile.forward_macs_per_step == t2_profile.forward_macs_per_step
    assert (
        sham_profile.differentiable_forward_macs_per_step
        < t2_profile.differentiable_forward_macs_per_step
    )
    assert sham_profile.training_macs_per_step < t2_profile.training_macs_per_step


def test_joint_matching_is_exact_deterministic_and_json_primitive() -> None:
    spec = _spec()
    batch_size = 7
    target_model = StaticArenaBaseline(spec, width=192, depth=3)
    target = profile_module(
        target_model, (spec.dummy_batch(batch_size),), batch_size=batch_size
    )
    first = match_static_controls(
        target, spec, config_path=CONFIG, batch_size=batch_size
    )
    second = match_static_controls(
        target, spec, config_path=CONFIG, batch_size=batch_size
    )
    assert first.feasible
    assert first.status == "MATCHED"
    assert first.parameter_matched.config.depth == 3
    assert first.parameter_matched.config.width == 192
    assert first.compute_matched.config == first.parameter_matched.config
    assert first.parameter_matched.mismatch_fraction == 0.0
    assert first.compute_matched.mismatch_fraction == 0.0
    assert first.to_json() == second.to_json()
    decoded = json.loads(first.to_json())
    assert decoded["selection_uses_performance"] is False
    assert decoded["arena_input"]["contains_program_id"] is False
    assert first.parameter_matched.build(spec)(spec.dummy_batch(2)).shape == (2, 2)


def test_infeasible_fixed_grid_is_reported_instead_of_hidden() -> None:
    spec = _spec()
    target = ResourceProfile(
        allocated_parameters=2_400_000,
        trainable_parameters=2_400_000,
        batch_size=1,
        forward_macs_per_step=329_218_107,
        differentiable_forward_macs_per_step=329_218_107,
        training_macs_per_step=987_654_321,
        mac_breakdown={"synthetic_target": 329_218_107},
    )
    report = match_static_controls(target, spec, config_path=CONFIG, batch_size=1)
    assert not report.feasible
    assert report.status == "NO_FEASIBLE_MATCH_IN_FIXED_GRID"
    with pytest.raises(RuntimeError, match="cannot satisfy"):
        report.assert_feasible()
    json.dumps(report.to_dict())


def test_loader_rejects_any_post_hoc_grid_change(tmp_path: Path) -> None:
    payload = json.loads(CONFIG.read_text(encoding="utf-8"))
    payload["resource_matching"]["candidate_grid"]["static_width"].append(640)
    changed = tmp_path / "changed.json"
    changed.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="fixed discovery grid"):
        load_discovery_resource_grid(changed)


def test_target_above_hard_cap_is_rejected() -> None:
    spec = _spec()
    target = ResourceProfile(
        allocated_parameters=2_500_001,
        trainable_parameters=2_500_001,
        batch_size=1,
        forward_macs_per_step=1,
        differentiable_forward_macs_per_step=1,
        training_macs_per_step=3,
        mac_breakdown={"target": 1},
    )
    with pytest.raises(ValueError, match="hard parameter cap"):
        match_static_controls(target, spec, config_path=CONFIG, batch_size=1)


def test_v12_supplement_includes_functional_memory_correction() -> None:
    supplement = v12_arena_functional_supplement(batch_size=64)
    assert supplement.forward_macs == 4_718_592 + 6_144
    assert supplement.differentiable_forward_macs == 4_718_592 + 6_144


def test_actual_v12_arena_profile_cannot_omit_functional_macs() -> None:
    batch_size = 64
    arena = PrimitiveArena()
    dataset = arena.dataset(ArenaSplit.TRAIN_DISCOVERY)
    batch = next(iter(DataLoader(dataset, batch_size=batch_size, shuffle=False)))
    model = build_pilot_model(
        arena,
        PilotCondition.SOL_FULL_T2,
        seed=50_991,
        device=torch.device("cpu"),
    )
    features = arena_features(batch, arena, torch.device("cpu"))
    without_functional = profile_module(
        model, ("primitive_arena", features), batch_size=batch_size
    )
    observed = profile_module(
        model,
        ("primitive_arena", features),
        batch_size=batch_size,
        supplement=v12_arena_functional_supplement(batch_size),
    )
    assert observed.allocated_parameters == 73_789
    assert observed.forward_macs_per_step == 59_822_208
    assert observed.differentiable_forward_macs_per_step == 59_822_208
    assert observed.training_macs_per_step == 179_466_624
    assert (
        observed.forward_macs_per_step - without_functional.forward_macs_per_step
        == 4_724_736
    )


def test_v12_r2_loader_discloses_posthoc_contract_and_locked_target() -> None:
    original = load_discovery_resource_grid(CONFIG)
    via_dispatch = load_resource_grid(CONFIG)
    assert original == via_dispatch
    assert original.static_widths == (128, 192, 256, 384, 512)
    assert not original.posthoc_amendment

    grid = load_v12_r2_resource_grid(CONFIG_R2)
    assert grid == load_resource_grid(CONFIG_R2)
    assert grid.static_widths == (120, 128, 192, 256, 384, 512)
    assert grid.previous_results_observed
    assert grid.posthoc_amendment
    assert grid.descriptive_only
    assert grid.evidence_status == "RETROSPECTIVE_DESCRIPTIVE_RESOURCE_CONTROL"
    assert grid.target_profile is not None
    assert grid.target_profile.allocated_parameters == 73_789
    assert grid.target_profile.training_macs_per_step == 179_466_624
    assert grid.target_profile_sha256 == (
        "54cdfb737c33a37d543c23761840be2a49b7307d5251a33e4af5572d7d269369"
    )


def test_v12_r2_matches_both_controls_but_remains_descriptive() -> None:
    grid = load_v12_r2_resource_grid(CONFIG_R2)
    assert grid.target_profile is not None
    report = match_static_controls(
        grid.target_profile,
        _spec(),
        config_path=CONFIG_R2,
        batch_size=64,
    )
    assert report.status == "MATCHED"
    assert report.feasible
    assert report.parameter_matched.config.depth == 4
    assert report.parameter_matched.config.width == 120
    assert report.parameter_matched.profiler_profile.allocated_parameters == 73_682
    assert report.parameter_matched.mismatch_fraction == pytest.approx(107 / 73_789)
    assert report.compute_matched.config.depth == 4
    assert report.compute_matched.config.width == 512
    assert report.compute_matched.profiler_profile.training_macs_per_step == 175_570_944
    assert report.compute_matched.mismatch_fraction == pytest.approx(
        3_895_680 / 179_466_624
    )
    payload = json.loads(report.to_json())
    assert payload["status"] == "MATCHED"
    assert payload["posthoc_amendment"] is True
    assert payload["descriptive_only"] is True
    assert payload["evidence_status"] == (
        "RETROSPECTIVE_DESCRIPTIVE_RESOURCE_CONTROL"
    )


def test_v12_r2_rejects_omitted_memory_correction_macs(tmp_path: Path) -> None:
    payload = json.loads(CONFIG_R2.read_text(encoding="utf-8"))
    payload["target_v12"]["explicit_functional_macs"][
        "memory_correction_forward_and_differentiable"
    ] = 0
    changed = tmp_path / "r2_missing_memory_macs.json"
    changed.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="functional MAC supplements are incomplete"):
        load_v12_r2_resource_grid(changed)
