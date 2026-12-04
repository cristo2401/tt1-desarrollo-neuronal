from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import pytest
import torch
from neurodev_phase5sol.primitives import PrimitiveLayout, PrimitiveSource
from torch import Tensor, nn

from neurodev_phase5sol1.contracts import canonical_coords, validate_primitive_batch
from neurodev_phase5sol1.ecology import (
    LEGACY_ACCESS_STATUS,
    AdapterKind,
    CIFAR100GridAdapter,
    CounterbalancedSchedule,
    EcologyExposure,
    EcologyFamily,
    ForbiddenExposureError,
    FreshEcologyHeads,
    HARTemporalAdapter,
    K49GridAdapter,
    RLEnvironmentProtocol,
    RLEnvironmentSpec,
    RLStateSetAdapter,
    RLTransitionSequenceAdapter,
    SupervisedFamilySpec,
    TextSetAdapter,
    audit_rl_spec,
    audit_supervised_manifest,
    build_retrospective_ecology,
    collect_transition_stream,
    counterbalanced_schedules,
    derive_rl_stream_seed,
    load_allowed_supervised_split,
    make_fresh_interface,
    reference_rl_specs,
    reference_supervised_specs,
    sha256_file,
)


def _canonical_sha256(value: object) -> str:
    import hashlib

    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _synthetic_text_family(root: Path) -> tuple[SupervisedFamilySpec, Path]:
    family_root = root / "text20"
    family_root.mkdir()
    features = torch.arange(6 * 4096, dtype=torch.float32).reshape(6, 4096)
    labels = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.long)
    prepared = family_root / "unsealed.pt"
    torch.save(
        {
            "schema_version": "3.5.1",
            "scenario": "text20",
            "features": features,
            "labels": labels,
            "splits": {
                "train": torch.tensor([0, 1, 2], dtype=torch.long),
                "development": torch.tensor([3], dtype=torch.long),
                "validation": torch.tensor([4, 5], dtype=torch.long),
            },
            "class_weights": torch.ones(3),
        },
        prepared,
    )
    prepared_sha = sha256_file(prepared)
    payload: dict[str, object] = {
        "schema_version": "3.5.1",
        "scenario": "text20",
        "domain": "synthetic_text",
        "source": "tiny synthetic fixture",
        "seed": 7,
        "input_features": 4096,
        "classes": 3,
        "class_names": ["zero", "one", "two"],
        "primary_metric": "balanced_accuracy",
        "prepared_file": "unsealed.pt",
        "prepared_sha256": prepared_sha,
        "preprocessor_file": None,
        "preprocessor_sha256": None,
        "source_train_sha256": {},
        "split_counts": {"train": 3, "development": 1, "validation": 2},
        "train_class_counts": [1, 1, 1],
        "imbalance_ratio": 1.0,
        "sealed_test_descriptor": {"path": "DO_NOT_OPEN_OR_RESOLVE"},
    }
    payload_hash = _canonical_sha256(payload)
    payload["manifest_hash"] = payload_hash
    manifest = family_root / "manifest.json"
    manifest.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    spec = SupervisedFamilySpec(
        family=EcologyFamily.TEXT20,
        domain="synthetic_text",
        input_features=4096,
        output_dimension=3,
        adapter_kind=AdapterKind.TEXT_FEATURE_SET,
        layout=PrimitiveLayout.SET,
        source_type=PrimitiveSource.LANGUAGE,
        manifest_file_sha256=sha256_file(manifest),
        manifest_payload_sha256=payload_hash,
        prepared_sha256=prepared_sha,
    )
    return spec, manifest


def _changed_tokens(before: Tensor, after: Tensor) -> list[int]:
    changed = (after - before).abs().sum(dim=-1).squeeze(0) > 0
    return torch.nonzero(changed, as_tuple=False).flatten().tolist()


def _make_projection_sensitive(
    module: TextSetAdapter | HARTemporalAdapter | K49GridAdapter | CIFAR100GridAdapter,
) -> None:
    projection = cast(nn.Linear, module.projection)
    with torch.no_grad():
        projection.weight.fill_(1.0)
        projection.bias.zero_()


def test_synthetic_manifest_and_prepared_sha_are_verified_before_allowed_load(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec, _ = _synthetic_text_family(tmp_path)
    audit = audit_supervised_manifest(tmp_path, spec, verify_prepared=True)
    assert audit.prepared_verified
    assert set(audit.allowed_split_counts) == {
        EcologyExposure.TRAIN,
        EcologyExposure.INTERNAL_DEVELOPMENT,
    }
    assert audit.to_dict()["legacy_access_status"] == LEGACY_ACCESS_STATUS
    assert "DO_NOT_OPEN_OR_RESOLVE" not in json.dumps(audit.to_dict())

    original_load = torch.load
    observed_kwargs: list[dict[str, object]] = []

    def guarded_load(*args: object, **kwargs: object) -> object:
        observed_kwargs.append(dict(kwargs))
        return original_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", guarded_load)
    train = load_allowed_supervised_split(audit, EcologyExposure.TRAIN)
    development = load_allowed_supervised_split(
        audit,
        EcologyExposure.INTERNAL_DEVELOPMENT,
    )
    assert len(train) == 3
    assert len(development) == 1
    assert train.to_dict()["validation_exposed"] is False
    assert all(item["weights_only"] is True and item["mmap"] is True for item in observed_kwargs)
    assert train.dataset_sha256 != development.dataset_sha256


def test_forbidden_split_is_rejected_before_torch_archive_access(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec, _ = _synthetic_text_family(tmp_path)
    audit = audit_supervised_manifest(tmp_path, spec, verify_prepared=True)
    calls = 0

    def forbidden_load(*args: object, **kwargs: object) -> object:
        del args, kwargs
        nonlocal calls
        calls += 1
        raise AssertionError("archive must not be accessed")

    monkeypatch.setattr(torch, "load", forbidden_load)
    with pytest.raises(ForbiddenExposureError):
        load_allowed_supervised_split(audit, cast(EcologyExposure, "validation"))
    with pytest.raises(ForbiddenExposureError):
        load_allowed_supervised_split(audit, cast(EcologyExposure, "sealed_test"))
    assert calls == 0


def test_prepared_hash_mismatch_fails_before_deserialisation(tmp_path: Path) -> None:
    spec, _ = _synthetic_text_family(tmp_path)
    prepared = tmp_path / "text20" / "unsealed.pt"
    with prepared.open("ab") as handle:
        handle.write(b"tampered")
    with pytest.raises(ValueError, match="prepared archive SHA"):
        audit_supervised_manifest(tmp_path, spec, verify_prepared=True)


def test_manifest_hash_pin_rejects_rewritten_metadata(tmp_path: Path) -> None:
    spec, manifest = _synthetic_text_family(tmp_path)
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["domain"] = "rewritten"
    manifest.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest file SHA"):
        audit_supervised_manifest(tmp_path, spec, verify_prepared=False)


def test_text_and_har_adapters_preserve_set_and_chronological_partitioning() -> None:
    text = TextSetAdapter()
    har = HARTemporalAdapter()
    _make_projection_sensitive(text)
    _make_projection_sensitive(har)

    text_zeros = torch.zeros(1, 4096)
    text_changed = text_zeros.clone()
    text_changed[0, 512 + 3] = 1.0
    text_before = text(text_zeros)
    text_after = text(text_changed)
    assert _changed_tokens(text_before.values, text_after.values) == [1]
    assert bool((text_before.coords == 0).all())
    assert bool((text_before.layout == int(PrimitiveLayout.SET)).all())
    assert bool((text_before.source_type == int(PrimitiveSource.LANGUAGE)).all())

    har_zeros = torch.zeros(1, 1152)
    har_changed = har_zeros.clone()
    har_changed[0, 2 * 128 + 33] = 1.0  # channel 2, chronological chunk 2
    har_before = har(har_zeros)
    har_after = har(har_changed)
    assert _changed_tokens(har_before.values, har_after.values) == [2]
    assert torch.equal(
        har_before.coords,
        canonical_coords(PrimitiveLayout.SEQUENCE, 1, like=har_before.values),
    )
    validate_primitive_batch(text_before)
    validate_primitive_batch(har_before)


@pytest.mark.parametrize(
    ("adapter", "features", "changed_index", "changed_token"),
    [
        (K49GridAdapter(), 784, 27 * 28 + 27, 7),
        (CIFAR100GridAdapter(), 3072, 2 * 1024 + 20 * 32 + 20, 6),
    ],
)
def test_vision_patch_adapters_preserve_2x4_grid_geometry(
    adapter: K49GridAdapter | CIFAR100GridAdapter,
    features: int,
    changed_index: int,
    changed_token: int,
) -> None:
    _make_projection_sensitive(adapter)
    zeros = torch.zeros(1, features)
    changed = zeros.clone()
    changed[0, changed_index] = 1.0
    before = adapter(zeros)
    after = adapter(changed)
    assert _changed_tokens(before.values, after.values) == [changed_token]
    assert torch.equal(
        before.coords,
        canonical_coords(PrimitiveLayout.GRID, 1, like=before.values),
    )
    assert bool((before.source_type == int(PrimitiveSource.VISION)).all())
    validate_primitive_batch(before)


def test_every_family_gets_fresh_adapter_and_head_outside_genome() -> None:
    expected_outputs = {
        EcologyFamily.TEXT20: 20,
        EcologyFamily.HAR: 6,
        EcologyFamily.K49LT: 49,
        EcologyFamily.CIFAR100: 100,
        EcologyFamily.CARTPOLE: 2,
        EcologyFamily.ACROBOT: 3,
    }
    for family in EcologyFamily:
        first = make_fresh_interface(family, seed=100)
        second = make_fresh_interface(family, seed=100)
        assert first.state_sha256 == second.state_sha256
        assert {id(parameter) for parameter in first.parameters()}.isdisjoint(
            {id(parameter) for parameter in second.parameters()}
        )
        assert first.head.output_dimension == expected_outputs[family]
        assert first.to_dict()["inside_genome"] is False
        first.assert_disjoint_from((nn.Parameter(torch.zeros(1)),))
        with pytest.raises(RuntimeError, match="overlaps"):
            first.assert_disjoint_from((next(first.parameters()),))


def test_optional_multihead_phenotype_keeps_all_fresh_heads_outside_genome() -> None:
    heads = FreshEcologyHeads(initialization_seed=55)
    hidden = torch.randn(2, 8, 48)
    valid = torch.ones(2, 8, dtype=torch.bool)
    assert heads(EcologyFamily.TEXT20, hidden, valid).shape == (2, 20)
    assert heads(EcologyFamily.CIFAR100, hidden, valid).shape == (2, 100)
    assert set(cast(dict[str, int], heads.to_dict()["heads"])) == {
        family.value for family in EcologyFamily
    }
    assert len(heads.state_sha256) == 64
    heads.assert_disjoint_from((nn.Parameter(torch.zeros(1)),))
    with pytest.raises(RuntimeError, match="overlap"):
        heads.assert_disjoint_from((next(heads.parameters()),))


def test_rl_set_and_sequence_adapters_preserve_state_geometry_and_validity() -> None:
    set_adapter = RLStateSetAdapter(4)
    set_batch = set_adapter(torch.randn(3, 4))
    assert set_batch.values.shape == (3, 8, 48)
    assert bool(set_batch.valid[:, :4].all())
    assert not bool(set_batch.valid[:, 4:].any())
    assert bool((set_batch.coords == 0).all())

    sequence_adapter = RLTransitionSequenceAdapter(6)
    history = torch.randn(3, 8, 6)
    valid = torch.zeros(3, 8, dtype=torch.bool)
    valid[:, -3:] = True
    sequence_batch = sequence_adapter(history, valid)
    assert sequence_batch.values.shape == (3, 8, 48)
    assert bool((sequence_batch.values[:, :-3] == 0).all())
    assert torch.equal(
        sequence_batch.coords,
        canonical_coords(PrimitiveLayout.SEQUENCE, 3, like=sequence_batch.values),
    )


class _TinyEnvironment:
    def __init__(self, dimension: int, horizon: int = 3) -> None:
        self.dimension = dimension
        self.horizon = horizon
        self.step_index = 0
        self.seed = 0
        self.closed = False

    def reset(self, *, seed: int) -> tuple[object, Mapping[str, object]]:
        self.seed = seed
        self.step_index = 0
        return [float(seed % 17)] * self.dimension, {}

    def step(self, action: int) -> tuple[object, float, bool, bool, Mapping[str, object]]:
        self.step_index += 1
        state = [float(self.seed % 17 + self.step_index + index) for index in range(self.dimension)]
        return state, float(action), self.step_index >= self.horizon, False, {}

    def close(self) -> None:
        self.closed = True


class _AlternatingPolicy:
    def __call__(self, observation: Tensor, action_count: int, generator: torch.Generator) -> int:
        del generator
        return int(observation.sum().item()) % action_count


def _tiny_rl_spec(family: EcologyFamily) -> RLEnvironmentSpec:
    if family is EcologyFamily.CARTPOLE:
        return RLEnvironmentSpec(
            family,
            "TinyCartPole-v0",
            4,
            2,
            4,
            AdapterKind.RL_STATE_SET,
            PrimitiveLayout.SET,
            "cartpole.yaml",
            "0" * 64,
        )
    return RLEnvironmentSpec(
        family,
        "TinyAcrobot-v0",
        6,
        3,
        4,
        AdapterKind.RL_TRANSITION_SEQUENCE,
        PrimitiveLayout.SEQUENCE,
        "acrobot.yaml",
        "0" * 64,
    )


def test_rl_transition_stream_is_runtime_only_deterministic_and_episode_safe() -> None:
    spec = _tiny_rl_spec(EcologyFamily.ACROBOT)
    first = collect_transition_stream(
        lambda: _TinyEnvironment(6),
        _AlternatingPolicy(),
        spec,
        exposure=EcologyExposure.TRAIN,
        episodes=2,
        seed=31,
    )
    second = collect_transition_stream(
        lambda: _TinyEnvironment(6),
        _AlternatingPolicy(),
        spec,
        exposure=EcologyExposure.TRAIN,
        episodes=2,
        seed=31,
    )
    assert first.stream_sha256 == second.stream_sha256
    assert len(first) == 6
    assert first.to_dict()["downloaded"] is False
    windows, valid = first.sequence_windows()
    assert windows.shape == (6, 8, 6)
    assert valid[0].sum().item() == 1
    assert valid[3].sum().item() == 1  # first transition of episode two
    adapted = RLTransitionSequenceAdapter(6)(windows, valid)
    validate_primitive_batch(adapted)
    development = collect_transition_stream(
        lambda: _TinyEnvironment(6),
        _AlternatingPolicy(),
        spec,
        exposure=EcologyExposure.INTERNAL_DEVELOPMENT,
        episodes=2,
        seed=31,
    )
    assert development.generation_seed == derive_rl_stream_seed(
        31, EcologyExposure.INTERNAL_DEVELOPMENT
    )
    assert development.stream_sha256 != first.stream_sha256


def test_forbidden_rl_exposure_is_rejected_before_environment_creation() -> None:
    calls = 0

    def factory() -> RLEnvironmentProtocol:
        nonlocal calls
        calls += 1
        return _TinyEnvironment(4)

    with pytest.raises(ForbiddenExposureError):
        collect_transition_stream(
            factory,
            _AlternatingPolicy(),
            _tiny_rl_spec(EcologyFamily.CARTPOLE),
            exposure=cast(EcologyExposure, "validation"),
            episodes=1,
            seed=1,
        )
    assert calls == 0


def test_williams_schedule_balances_position_and_ordered_carryover() -> None:
    schedules = counterbalanced_schedules()
    assert len(schedules) == 6
    assert all(isinstance(schedule, CounterbalancedSchedule) for schedule in schedules)
    for position in range(6):
        assert {schedule.family_order[position] for schedule in schedules} == set(EcologyFamily)
    carryover = {
        pair
        for schedule in schedules
        for pair in zip(schedule.family_order[:-1], schedule.family_order[1:])
    }
    expected = {(left, right) for left in EcologyFamily for right in EcologyFamily if left != right}
    assert carryover == expected
    assert len({schedule.sha256() for schedule in schedules}) == 6


def test_real_reference_manifests_and_rl_specs_smoke_without_mapping_archives(tmp_path: Path) -> None:
    workspace = Path(__file__).resolve().parents[2]
    # Bind the regenerated tensors to their pinned metadata. sklearn versions
    # can serialize the text vectorizer and corpus cache differently.
    frozen = Path(__file__).parent / "fixtures" / "ecology_manifests"
    data_root = tmp_path
    for spec in reference_supervised_specs():
        family = spec.family.value
        directory = data_root / family
        directory.mkdir()
        for metadata in (frozen / family).iterdir():
            (directory / metadata.name).write_bytes(metadata.read_bytes())
        raw = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        archive = workspace / "phase3_5" / "data_multidomain" / family / raw["prepared_file"]
        assert sha256_file(archive) == spec.prepared_sha256
        (directory / archive.name).symlink_to(archive)
    config_root = workspace / "phase3_5" / "configs" / "multidomain"
    supervised = tuple(
        audit_supervised_manifest(data_root, spec, verify_prepared=False)
        for spec in reference_supervised_specs()
    )
    rl = tuple(audit_rl_spec(config_root, spec) for spec in reference_rl_specs())
    assert [audit.spec.family for audit in supervised] == list(EcologyFamily)[:4]
    assert [audit.spec.family for audit in rl] == list(EcologyFamily)[4:]
    assert not any(audit.prepared_verified for audit in supervised)

    suite = build_retrospective_ecology(data_root, config_root, verify_prepared=False)
    payload = suite.to_dict()
    assert payload["families"] == [family.value for family in EcologyFamily]
    assert payload["validation_exposed"] is False
    assert payload["sealed_test_exposed"] is False
    assert payload["legacy_access_status"] == LEGACY_ACCESS_STATUS
    assert payload["suite_sha256"] == suite.sha256()
    json.dumps(payload, allow_nan=False)
