from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import cast

import pytest
import torch
from torch import Tensor

import neurodev_phase5sol1.inheritance as inheritance_module
import neurodev_phase5sol1.provenance as provenance_module
from neurodev_phase5sol1.controls import (
    INTERVENTION_PLANS,
    P589_ORIGINAL_BASELINE,
    BaselineExecution,
    ComponentMode,
    Intervention,
    build_paired_fresh_bodies,
    controlled_snapshot_per_tensor,
    crossed_donor_for,
)
from neurodev_phase5sol1.inheritance import (
    ALL_HERITABLE_COMPONENTS,
    ComponentSnapshot,
    DonorBundle,
    HeritableComponent,
    load_p589_sensor_package,
    read_p589_sensor_package,
    transactional_import,
)
from neurodev_phase5sol1.provenance import (
    EXPECTED_P589_SENSOR_TENSORS,
    CheckpointVerificationError,
    diff_tensor_states,
    tensor_state_sha256,
)

PHASE_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = PHASE_ROOT / "configs" / "upstream_manifest.json"


def _component_shapes() -> dict[HeritableComponent, dict[str, tuple[int, ...]]]:
    sensor = {
        key.removeprefix("genome."): contract.shape
        for key, contract in EXPECTED_P589_SENSOR_TENSORS.items()
    }
    return {
        HeritableComponent.SENSOR_PACKAGE: sensor,
        HeritableComponent.STRUCTURAL_DNA: {"blueprint": (4,)},
        HeritableComponent.SKILL_WEIGHTS: {"bank.weight": (3, 4)},
        HeritableComponent.REGULATORY_POLICY: {"policy.weight": (5,)},
        HeritableComponent.SLOW_PROTOTYPES: {"prototypes": (2, 3)},
    }


class DummyCarrier:
    def __init__(self, seed: int) -> None:
        generator = torch.Generator(device="cpu").manual_seed(seed)
        self._bindings: dict[HeritableComponent, dict[str, str]] = {}
        self._state: dict[str, Tensor] = {
            "phenotype.adapter": torch.randn(2, 2, generator=generator),
            "phenotype.head": torch.randn(2, generator=generator),
        }
        for component, tensors in _component_shapes().items():
            bindings: dict[str, str] = {}
            for local_key, shape in tensors.items():
                body_key = f"heritable.{component.value}.{local_key}"
                bindings[local_key] = body_key
                self._state[body_key] = torch.randn(shape, generator=generator)
            self._bindings[component] = bindings
        self.fail_once: HeritableComponent | None = None

    def export_component(self, component: HeritableComponent) -> ComponentSnapshot:
        bindings = self._bindings[component]
        return ComponentSnapshot(
            component=component,
            tensors={
                local_key: self._state[body_key].detach().cpu().clone()
                for local_key, body_key in bindings.items()
            },
            body_state_keys=dict(bindings),
            metadata={"abi": "dummy-v1"},
        )

    def import_component(self, snapshot: ComponentSnapshot) -> None:
        template = self.export_component(snapshot.component)
        if set(snapshot.tensors) != set(template.tensors):
            raise ValueError("dummy component key mismatch")
        for index, local_key in enumerate(sorted(snapshot.tensors)):
            source = snapshot.tensors[local_key]
            target = self._state[template.body_state_keys[local_key]]
            if source.shape != target.shape or source.dtype != target.dtype:
                raise ValueError("dummy component tensor mismatch")
            target.copy_(source)
            if self.fail_once is snapshot.component and index == 0:
                self.fail_once = None
                raise RuntimeError("injected partial adapter failure")

    def state_dict(self) -> Mapping[str, Tensor]:
        return self._state


class DummyFactory:
    def fresh_body(self, *, seed: int) -> DummyCarrier:
        return DummyCarrier(seed)


def _bundle(donor_id: int, seed: int) -> DonorBundle:
    carrier = DummyCarrier(seed)
    return DonorBundle(
        donor_id=donor_id,
        components={
            component: carrier.export_component(component)
            for component in ALL_HERITABLE_COMPONENTS
        },
        provenance={"test_donor": str(donor_id)},
    )


def _clone_state(carrier: DummyCarrier) -> dict[str, Tensor]:
    return {
        key: value.detach().cpu().clone()
        for key, value in carrier.state_dict().items()
    }


def test_real_p589_loader_extracts_only_the_permitted_sensor_package() -> None:
    historical = read_p589_sensor_package(MANIFEST_PATH, 9001)

    assert len(historical.snapshot.tensors) == 33
    assert set(historical.snapshot.tensors) == {
        key.removeprefix("genome.") for key in EXPECTED_P589_SENSOR_TENSORS
    }
    assert not any("substrate" in key for key in historical.snapshot.tensors)
    assert "fusion_gate" not in historical.snapshot.tensors
    assert historical.family_names == (
        "text20",
        "har",
        "k49lt",
        "cifar100",
        "cartpole",
        "acrobot",
    )


def test_real_p589_load_changes_only_registered_sensor_keys() -> None:
    target = DummyCarrier(seed=17)
    before = _clone_state(target)

    audit = load_p589_sensor_package(target, MANIFEST_PATH, 9001)
    after = _clone_state(target)
    diff = diff_tensor_states(before, after)
    sensor_keys = set(
        target.export_component(HeritableComponent.SENSOR_PACKAGE).body_state_keys.values()
    )

    assert diff.changed
    assert set(diff.changed) <= sensor_keys
    assert not diff.left_only and not diff.right_only
    assert audit.imported_component == "SENSOR_PACKAGE"
    assert set(audit.mutation.changed_body_keys) <= sensor_keys
    assert audit.excluded_historical_state


def test_hash_failure_does_not_mutate_destination(monkeypatch: pytest.MonkeyPatch) -> None:
    target = DummyCarrier(seed=21)
    before = _clone_state(target)
    monkeypatch.setattr(provenance_module, "sha256_file", lambda _path: "0" * 64)

    with pytest.raises(CheckpointVerificationError, match="SHA-256 mismatch"):
        load_p589_sensor_package(target, MANIFEST_PATH, 9001)

    assert diff_tensor_states(before, target.state_dict()).is_empty


@pytest.mark.parametrize("corruption", ["condition", "families", "shape"])
def test_payload_failure_does_not_mutate_destination(
    monkeypatch: pytest.MonkeyPatch, corruption: str
) -> None:
    checkpoint = (
        PHASE_ROOT.parent
        / "phase5_89/artifacts/canonical/lifetimes/9001_GATED_MODAL_STAGED.pt"
    )
    raw = cast(
        dict[str, object],
        torch.load(checkpoint, map_location="cpu", weights_only=True),
    )
    payload = dict(raw)
    if corruption == "condition":
        payload["condition"] = "GATED_MODAL_UNSTAGED"
    elif corruption == "families":
        families = list(cast(list[object], payload["families"]))
        families.reverse()
        payload["families"] = families
    else:
        state = dict(cast(dict[str, Tensor], payload["model_state_dict"]))
        state["genome.gates.har"] = torch.zeros(2)
        payload["model_state_dict"] = state
    target = DummyCarrier(seed=22)
    before = _clone_state(target)
    monkeypatch.setattr(inheritance_module.torch, "load", lambda *_args, **_kwargs: payload)

    with pytest.raises(CheckpointVerificationError):
        load_p589_sensor_package(target, MANIFEST_PATH, 9001)

    assert diff_tensor_states(before, target.state_dict()).is_empty


def test_partial_adapter_failure_rolls_back_exact_bytes() -> None:
    target = DummyCarrier(seed=31)
    donor = DummyCarrier(seed=32)
    before = _clone_state(target)
    target.fail_once = HeritableComponent.SKILL_WEIGHTS

    with pytest.raises(RuntimeError, match="injected partial"):
        transactional_import(
            target,
            (donor.export_component(HeritableComponent.SKILL_WEIGHTS),),
        )

    assert tensor_state_sha256(target.state_dict()) == tensor_state_sha256(before)
    assert diff_tensor_states(before, target.state_dict()).is_empty


def test_all_intervention_plans_build_audited_fresh_pairs() -> None:
    donor = _bundle(9001, 101)
    crossed = _bundle(9002, 202)
    factory = DummyFactory()

    for intervention in Intervention:
        pair = build_paired_fresh_bodies(
            factory,
            donor,
            intervention,
            seed=777,
            crossed_donor=(
                crossed if intervention is Intervention.CROSSED_DONOR else None
            ),
        )
        assert pair.audit.fresh_body_pair_exact
        assert pair.audit.optimizer_and_replay_inheritance_forbidden
        assert set(pair.audit.observed_difference_keys) <= set(
            pair.audit.authorized_difference_keys
        )
        if intervention is Intervention.FULL_RESET:
            assert not pair.audit.observed_difference_keys
            assert pair.audit.treatment_body_sha256 == pair.audit.reset_body_sha256
        else:
            assert pair.audit.authorized_difference_keys


def test_random_controls_are_strictly_within_tensor() -> None:
    source = ComponentSnapshot(
        HeritableComponent.SKILL_WEIGHTS,
        {
            "matrix": torch.arange(12, dtype=torch.float32).reshape(3, 4),
            "scalar": torch.tensor(2.5),
            "integer": torch.tensor([1, 2], dtype=torch.int64),
        },
        {},
        {"source": "test"},
    )
    reset = ComponentSnapshot(
        HeritableComponent.SKILL_WEIGHTS,
        {
            "matrix": torch.zeros(3, 4),
            "scalar": torch.tensor(-1.0),
            "integer": torch.tensor([8, 9], dtype=torch.int64),
        },
        {
            "matrix": "skills.matrix",
            "scalar": "skills.scalar",
            "integer": "skills.integer",
        },
        {"abi": "test"},
    )

    shuffled, shuffled_audit = controlled_snapshot_per_tensor(
        source, reset, ComponentMode.SHUFFLED_PER_TENSOR, seed=4
    )
    assert torch.equal(
        shuffled.tensors["matrix"].flatten().sort().values,
        source.tensors["matrix"].flatten().sort().values,
    )
    assert shuffled.tensors["scalar"].item() == source.tensors["scalar"].item()
    assert torch.equal(shuffled.tensors["integer"], reset.tensors["integer"])
    assert "scalar" in shuffled_audit.degenerate_keys
    assert "integer" in shuffled_audit.nonfloating_reset_keys

    matched, _ = controlled_snapshot_per_tensor(
        source, reset, ComponentMode.MOMENT_MATCHED_PER_TENSOR, seed=5
    )
    assert torch.isclose(
        matched.tensors["matrix"].mean(), source.tensors["matrix"].mean(), atol=1e-6
    )
    assert torch.isclose(
        matched.tensors["matrix"].std(unbiased=False),
        source.tensors["matrix"].std(unbiased=False),
        atol=1e-6,
    )


def test_crossed_donor_and_external_baseline_declarations_are_unambiguous() -> None:
    assert crossed_donor_for(9001, range(9001, 9009)) == 9002
    assert crossed_donor_for(9008, range(9001, 9009)) == 9001
    assert P589_ORIGINAL_BASELINE.execution is BaselineExecution.EXTERNAL_PROCESS
    assert P589_ORIGINAL_BASELINE.bridge_equivalent is False
    assert P589_ORIGINAL_BASELINE.allowed_imports == ("SENSOR_PACKAGE",)
    assert set(INTERVENTION_PLANS) == set(Intervention)
