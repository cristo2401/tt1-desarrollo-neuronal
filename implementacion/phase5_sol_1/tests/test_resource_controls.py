from __future__ import annotations

import json
from itertools import pairwise

import pytest
import torch
from torch import nn

from neurodev_phase5sol1.resource_controls import (
    AnalyticResourceProfile,
    AnalyticResourceProfileProvider,
    ClosedStaticGrid,
    MatchObjective,
    NoPrimitivesResourceSham,
    ReadoutHeadSpec,
    ResourceControlKind,
    ResourceMatchError,
    ResourceWorkPlan,
    StaticCandidateSpec,
    StaticPrimitiveControl,
    WorkCounter,
    analytic_resource_profile_from_module,
    match_static_control,
    match_static_controls,
    no_primitives_sham_profile,
    static_resource_profile,
)


def _plan() -> ResourceWorkPlan:
    return ResourceWorkPlan(
        optimizer_updates=3,
        batches_per_update=2,
        probe_evaluations=4,
        search_work_units=2,
        search_forward_macs=17,
        search_backward_macs=9,
    )


def _target_with_counts(
    *,
    head: ReadoutHeadSpec,
    resident_parameters: int,
    forward_macs_per_batch: int,
    batch_size: int = 5,
) -> AnalyticResourceProfile:
    return AnalyticResourceProfile(
        label="developmental_target",
        control_kind=ResourceControlKind.TARGET,
        batch_size=batch_size,
        head=head,
        resident_parameters=resident_parameters,
        active_parameters=resident_parameters,
        forward_macs_per_batch=forward_macs_per_batch,
        work_plan=_plan(),
        resident_parameter_breakdown=(("target", resident_parameters),),
        active_parameter_breakdown=(("target", resident_parameters),),
        forward_mac_breakdown=(("target", forward_macs_per_batch),),
    )


def test_work_counter_requires_exact_optimizer_probe_and_search_work() -> None:
    plan = _plan()
    counter = WorkCounter(plan)
    counter.record_optimizer_update(3)
    counter.record_training_batch(6)
    counter.record_probe(4)
    counter.record_search_work(units=1, forward_macs=7, backward_macs=4)
    counter.record_search_work(units=1, forward_macs=10, backward_macs=5)

    receipt = counter.receipt()
    assert receipt.is_exact
    assert receipt.to_dict()["plan_sha256"] == plan.sha256()
    assert len(receipt.sha256()) == 64
    json.dumps(receipt.to_dict(), allow_nan=False)


def test_work_counter_fails_closed_on_underwork_and_overwork() -> None:
    counter = WorkCounter(_plan())
    counter.record_optimizer_update(2)
    counter.record_training_batch(6)
    with pytest.raises(RuntimeError, match="work mismatch"):
        counter.receipt()
    with pytest.raises(RuntimeError, match="optimizer updates exceeded"):
        counter.record_optimizer_update(2)

    search_counter = WorkCounter(_plan())
    with pytest.raises(RuntimeError, match="search forward MACs exceeded"):
        search_counter.record_search_work(units=1, forward_macs=18)


def test_no_primitives_sham_is_forward_neutral_but_executes_autograd_path() -> None:
    torch.manual_seed(11)
    shadow_path = nn.Linear(48, 48, bias=False)
    sham = NoPrimitivesResourceSham(shadow_path)
    values = torch.randn(3, 8, 48, requires_grad=True)

    output = sham(values)
    assert torch.equal(output, values)
    output.square().sum().backward()
    assert shadow_path.weight.grad is not None
    assert bool((shadow_path.weight.grad != 0).any())


def test_sham_profile_requires_exact_reference_plan_and_preserves_all_counts() -> None:
    spec = StaticCandidateSpec(12, 2, ReadoutHeadSpec(4))
    reference = static_resource_profile(
        spec,
        batch_size=5,
        work_plan=_plan(),
        label="primitive_reference",
    )
    counter = WorkCounter(_plan())
    counter.record_optimizer_update(3)
    counter.record_training_batch(6)
    counter.record_probe(4)
    counter.record_search_work(units=2, forward_macs=17, backward_macs=9)

    sham = no_primitives_sham_profile(reference, counter.receipt())
    assert sham.control_kind is ResourceControlKind.NO_PRIMITIVES_RESOURCE_SHAM
    assert sham.resident_parameters == reference.resident_parameters
    assert sham.active_parameters == reference.active_parameters
    assert sham.training_macs_total == reference.training_macs_total
    assert sham.probe_macs_total == reference.probe_macs_total
    assert sham.search_macs_total == reference.search_macs_total

    other_plan = ResourceWorkPlan(1, 1, 0, 0, 0)
    other_counter = WorkCounter(other_plan)
    other_counter.record_optimizer_update()
    other_counter.record_training_batch()
    with pytest.raises(RuntimeError, match="reference work plan"):
        no_primitives_sham_profile(reference, other_counter.receipt())


def test_static_control_uses_fixed_input_shared_head_and_exact_parameter_profile() -> None:
    spec = StaticCandidateSpec(16, 2, ReadoutHeadSpec(5))
    model = StaticPrimitiveControl(spec)
    values = torch.randn(4, 8, 48)
    valid = torch.ones(4, 8, dtype=torch.bool)
    valid[:, -2:] = False

    logits = model(values, valid)
    profile = model.analytic_resource_profile(
        batch_size=4,
        work_plan=_plan(),
        control_kind=ResourceControlKind.STATIC_PARAMETER_MATCHED,
        label="static",
    )
    assert logits.shape == (4, 5)
    assert profile.input_shape == (8, 48)
    assert profile.head.kind == "MASKED_MEAN_LAYERNORM_LINEAR"
    assert profile.resident_parameters == sum(parameter.numel() for parameter in model.parameters())
    assert profile.active_parameters == profile.resident_parameters
    assert profile.backward_macs_per_batch == 2 * profile.forward_macs_per_batch
    assert profile.training_macs_per_step == 2 * profile.training_macs_per_batch
    assert profile.training_macs_total == 3 * profile.training_macs_per_step
    assert isinstance(model, AnalyticResourceProfileProvider)
    json.dumps(profile.to_dict(), allow_nan=False)


def test_static_profile_mac_breakdown_is_auditable() -> None:
    batch_size = 7
    spec = StaticCandidateSpec(10, 2, ReadoutHeadSpec(3))
    profile = static_resource_profile(spec, batch_size=batch_size, work_plan=_plan())
    dimensions = (384, 10, 10, 384)
    trunk_weights = sum(left * right for left, right in pairwise(dimensions))
    expected_forward = batch_size * (trunk_weights + 48 * 3)

    assert profile.forward_macs_per_batch == expected_forward
    assert sum(dict(profile.forward_mac_breakdown).values()) == expected_forward
    assert sum(dict(profile.resident_parameter_breakdown).values()) == profile.resident_parameters
    assert len(profile.sha256()) == 64


def test_module_profiler_counts_unique_resident_and_explicit_active_tensors() -> None:
    head = ReadoutHeadSpec(3)
    spec = StaticCandidateSpec(10, 2, head)
    model = StaticPrimitiveControl(spec)
    static_profile = static_resource_profile(spec, batch_size=7, work_plan=_plan())
    active_names = tuple(
        name for name, _ in model.named_parameters() if name.startswith("trunk.")
    )
    profiled = analytic_resource_profile_from_module(
        model,
        active_parameter_names=active_names,
        forward_mac_breakdown=dict(static_profile.forward_mac_breakdown),
        batch_size=7,
        head=head,
        work_plan=_plan(),
        control_kind=ResourceControlKind.TARGET,
        label="explicit_target",
    )

    assert profiled.resident_parameters == static_profile.resident_parameters
    assert profiled.active_parameters < profiled.resident_parameters
    assert set(dict(profiled.active_parameter_breakdown)) == set(active_names)
    with pytest.raises(ValueError, match="unknown active"):
        analytic_resource_profile_from_module(
            model,
            active_parameter_names=("not.a.parameter",),
            forward_mac_breakdown={"declared": 1},
            batch_size=7,
            head=head,
            work_plan=_plan(),
            control_kind=ResourceControlKind.TARGET,
            label="invalid",
        )


def test_closed_matcher_can_select_different_parameter_and_mac_controls() -> None:
    head = ReadoutHeadSpec(6)
    parameter_spec = StaticCandidateSpec(7, 1, head)
    mac_spec = StaticCandidateSpec(13, 3, head)
    grid = ClosedStaticGrid("preregistered", (parameter_spec, mac_spec))
    parameter_profile = static_resource_profile(
        parameter_spec,
        batch_size=5,
        work_plan=_plan(),
    )
    mac_profile = static_resource_profile(mac_spec, batch_size=5, work_plan=_plan())
    target = _target_with_counts(
        head=head,
        resident_parameters=parameter_profile.resident_parameters,
        forward_macs_per_batch=mac_profile.forward_macs_per_batch,
    )

    matches = match_static_controls(target, grid)
    assert matches.parameter_matched.candidate == parameter_spec
    assert matches.parameter_matched.relative_error == 0.0
    assert matches.train_mac_matched.candidate == mac_spec
    assert matches.train_mac_matched.relative_error == 0.0
    assert matches.parameter_matched.grid_sha256 == grid.sha256()
    assert matches.parameter_matched.target_profile_sha256 == target.sha256()
    payload = matches.to_dict()
    assert payload["parameter_matched"]["selection_uses_task_performance"] is False
    assert len(matches.parameter_matched.sha256()) == 64
    assert len(matches.sha256()) == 64
    json.dumps(payload, allow_nan=False)


def test_parameter_match_fails_if_closed_grid_has_no_candidate_within_one_percent() -> None:
    head = ReadoutHeadSpec(2)
    candidate = StaticCandidateSpec(8, 1, head)
    grid = ClosedStaticGrid("too-small", (candidate,))
    profile = static_resource_profile(candidate, batch_size=5, work_plan=_plan())
    target = _target_with_counts(
        head=head,
        resident_parameters=2 * profile.resident_parameters,
        forward_macs_per_batch=profile.forward_macs_per_batch,
    )

    with pytest.raises(ResourceMatchError, match=r"tolerance=0\.01000000"):
        match_static_control(target, grid, MatchObjective.RESIDENT_PARAMETERS)


def test_train_mac_match_fails_if_closed_grid_has_no_candidate_within_five_percent() -> None:
    head = ReadoutHeadSpec(2)
    candidate = StaticCandidateSpec(8, 1, head)
    grid = ClosedStaticGrid("too-slow", (candidate,))
    profile = static_resource_profile(candidate, batch_size=5, work_plan=_plan())
    target = _target_with_counts(
        head=head,
        resident_parameters=profile.resident_parameters,
        forward_macs_per_batch=2 * profile.forward_macs_per_batch,
    )

    with pytest.raises(ResourceMatchError, match=r"tolerance=0\.05000000"):
        match_static_control(target, grid, MatchObjective.TRAIN_MACS_PER_STEP)


def test_closed_grid_rejects_duplicate_candidates_and_head_mismatch() -> None:
    head = ReadoutHeadSpec(2)
    candidate = StaticCandidateSpec(8, 1, head)
    with pytest.raises(ValueError, match="unique"):
        ClosedStaticGrid("duplicate", (candidate, candidate))

    target = _target_with_counts(
        head=ReadoutHeadSpec(3),
        resident_parameters=100,
        forward_macs_per_batch=100,
    )
    grid = ClosedStaticGrid("head-two", (candidate,))
    with pytest.raises(ResourceMatchError, match="same readout head"):
        match_static_control(target, grid, MatchObjective.RESIDENT_PARAMETERS)


def test_resource_controls_reject_wrong_tensor_contracts() -> None:
    model = StaticPrimitiveControl(StaticCandidateSpec(8, 1, ReadoutHeadSpec(2)))
    with pytest.raises(ValueError, match=r"\[batch, 8, 48\]"):
        model(torch.randn(2, 7, 48))
    with pytest.raises(ValueError, match="valid mask"):
        model(torch.randn(2, 8, 48), torch.ones(2, 8))
    invalid = torch.zeros(2, 8, dtype=torch.bool)
    with pytest.raises(ValueError, match="at least one valid"):
        model(torch.randn(2, 8, 48), invalid)
