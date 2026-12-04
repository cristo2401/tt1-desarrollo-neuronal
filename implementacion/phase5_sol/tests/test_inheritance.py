from __future__ import annotations

from pathlib import Path

import pytest
import torch

from neurodev_phase5sol.inheritance import (
    COMPONENT_REGISTRY,
    ControlMode,
    HeritableComponent,
    SOLP589Organism,
    build_fresh_body_pair,
    capture_component,
    component_sha256,
    controlled_snapshot,
)
from neurodev_phase5sol.model import InterfaceSpec
from neurodev_phase5sol.primitives import (
    AlgebraNode,
    AlgebraOp,
    AlgebraProgram,
    PrimitiveLayout,
    PrimitiveSource,
    TensorSignature,
)


def _interfaces() -> list[InterfaceSpec]:
    return [
        InterfaceSpec("text", 16, 3, PrimitiveSource.LANGUAGE, PrimitiveLayout.SET),
        InterfaceSpec(
            "temporal",
            36,
            2,
            PrimitiveSource.TEMPORAL,
            PrimitiveLayout.SEQUENCE,
            channels=9,
            length=4,
        ),
        InterfaceSpec(
            "vision",
            16,
            4,
            PrimitiveSource.VISION,
            PrimitiveLayout.GRID,
            height=4,
            width=4,
        ),
        InterfaceSpec("control", 4, 2, PrimitiveSource.CONTROL, PrimitiveLayout.SET),
    ]


def _synthetic_p589_checkpoint(path: Path, seed: int = 77) -> SOLP589Organism:
    torch.manual_seed(seed)
    source = SOLP589Organism(_interfaces())
    with torch.no_grad():
        for index, parameter in enumerate(source.sensor_bridge.sensor.parameters()):
            parameter.add_(0.03 * (index + 1))
        for parameter in source.sensor_bridge.substrate.parameters():
            parameter.add_(0.07)
    state: dict[str, torch.Tensor] = {}
    for name, value in source.sensor_bridge.sensor.state_dict().items():
        state[f"genome.{name}"] = value.detach().clone()
    for name, value in source.sensor_bridge.substrate.state_dict().items():
        state[f"genome.substrate.encoder.{name}"] = value.detach().clone()
    # Datos explícitamente prohibidos: el loader debe ignorarlos.
    state["heads.text.weight"] = torch.full((3, 48), 999.0)
    state["heads.text.bias"] = torch.full((3,), 999.0)
    state["adapters.text.weight"] = torch.full((128, 16), 999.0)
    torch.save(
        {
            "schema": "phase5.89-checkpoint-v1",
            "condition": "GATED_MODAL_STAGED",
            "model_state_dict": state,
        },
        path,
    )
    return source


def _module_equal(left: torch.nn.Module, right: torch.nn.Module) -> bool:
    left_state = left.state_dict()
    right_state = right.state_dict()
    return set(left_state) == set(right_state) and all(
        torch.equal(left_state[key], right_state[key]) for key in left_state
    )


def _floating_flat(snapshot_state: dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.cat(
        [
            value.detach().float().flatten()
            for key, value in sorted(snapshot_state.items())
            if value.is_floating_point()
        ]
    )


def test_sensor_pair_changes_only_registered_package_and_forwards(tmp_path: Path) -> None:
    checkpoint = tmp_path / "p589.pt"
    source = _synthetic_p589_checkpoint(checkpoint)
    pair = build_fresh_body_pair(
        checkpoint,
        _interfaces(),
        seed=501,
        interventions={HeritableComponent.SENSOR_PACKAGE: ControlMode.RESET},
    )
    assert component_sha256(
        capture_component(pair.inherited, HeritableComponent.SENSOR_PACKAGE)
    ) == component_sha256(capture_component(source, HeritableComponent.SENSOR_PACKAGE))
    assert component_sha256(
        capture_component(pair.control, HeritableComponent.SENSOR_PACKAGE)
    ) != component_sha256(capture_component(source, HeritableComponent.SENSOR_PACKAGE))
    assert _module_equal(pair.inherited.core.adapters, pair.control.core.adapters)
    assert _module_equal(pair.inherited.core.heads, pair.control.core.heads)
    assert _module_equal(
        pair.inherited.sensor_bridge.substrate,
        pair.control.sensor_bridge.substrate,
    )
    assert pair.audit.adapters_heads_fresh_and_paired
    assert pair.audit.optimizer_reset and pair.audit.replay_reset
    assert pair.audit.common_substrate_paired_not_attributed
    assert not any(
        parameter.requires_grad
        for parameter in pair.inherited.sensor_bridge.substrate.parameters()
    )
    sensor_path = COMPONENT_REGISTRY[HeritableComponent.SENSOR_PACKAGE].module_paths[0]
    assert all(key.startswith(f"{sensor_path}.") for key in pair.audit.authorized_difference_keys)
    assert not pair.inherited.core.pattern_branches

    for interface, features, outputs in (
        ("text", 16, 3),
        ("temporal", 36, 2),
        ("vision", 16, 4),
        ("control", 4, 2),
    ):
        result = pair.inherited(interface, torch.randn(2, features))
        assert result.logits.shape == (2, outputs)
        assert result.patterns.shape == (2, 8, 48)


@pytest.mark.parametrize("mode", (ControlMode.MOMENT_MATCHED, ControlMode.SHUFFLED))
def test_randomized_sensor_controls_are_deterministic_and_moment_matched(
    tmp_path: Path, mode: ControlMode
) -> None:
    checkpoint = tmp_path / "p589.pt"
    _synthetic_p589_checkpoint(checkpoint)
    first = build_fresh_body_pair(
        checkpoint,
        _interfaces(),
        seed=611,
        interventions={HeritableComponent.SENSOR_PACKAGE: mode},
    )
    second = build_fresh_body_pair(
        checkpoint,
        _interfaces(),
        seed=611,
        interventions={HeritableComponent.SENSOR_PACKAGE: mode},
    )
    first_control = capture_component(first.control, HeritableComponent.SENSOR_PACKAGE)
    second_control = capture_component(second.control, HeritableComponent.SENSOR_PACKAGE)
    inherited = capture_component(first.inherited, HeritableComponent.SENSOR_PACKAGE)
    assert component_sha256(first_control) == component_sha256(second_control)
    control_values = _floating_flat(first_control.state)
    inherited_values = _floating_flat(inherited.state)
    assert control_values.mean().item() == pytest.approx(inherited_values.mean().item(), abs=1e-6)
    assert control_values.std(unbiased=False).item() == pytest.approx(
        inherited_values.std(unbiased=False).item(), abs=1e-6
    )
    assert not torch.equal(control_values, inherited_values)
    if mode is ControlMode.SHUFFLED:
        assert torch.equal(control_values.sort().values, inherited_values.sort().values)


def test_recycler_algebra_and_memory_copy_only_when_requested(tmp_path: Path) -> None:
    checkpoint = tmp_path / "p589.pt"
    _synthetic_p589_checkpoint(checkpoint)
    torch.manual_seed(701)
    donor = SOLP589Organism(_interfaces())
    with torch.no_grad():
        donor.core.recycler.qkv.weight.add_(1.0)
        algebra_projection = donor.core.recycler.algebra.projections["residual_projection"]
        assert isinstance(algebra_projection, torch.nn.Linear)
        algebra_projection.weight.fill_(0.25)
        donor.core.residual_memory.slots[0].fill_(0.5)
        donor.core.residual_memory.counts[0] = 4
    components = {
        HeritableComponent.RECYCLER: ControlMode.RESET,
        HeritableComponent.ALGEBRA_BLUEPRINT: ControlMode.RESET,
        HeritableComponent.RESIDUAL_MEMORY: ControlMode.RESET,
    }
    pair = build_fresh_body_pair(
        checkpoint,
        _interfaces(),
        seed=702,
        interventions=components,
        sol_donor=donor,
    )
    for component in components:
        assert component_sha256(capture_component(pair.inherited, component)) == (
            component_sha256(capture_component(donor, component))
        )
        assert component_sha256(capture_component(pair.control, component)) != (
            component_sha256(capture_component(donor, component))
        )
    # SENSOR_PACKAGE no fue tratado: permanece fresco e idéntico.
    assert component_sha256(
        capture_component(pair.inherited, HeritableComponent.SENSOR_PACKAGE)
    ) == component_sha256(
        capture_component(pair.control, HeritableComponent.SENSOR_PACKAGE)
    )


def test_blueprint_mismatch_is_rejected(tmp_path: Path) -> None:
    checkpoint = tmp_path / "p589.pt"
    _synthetic_p589_checkpoint(checkpoint)
    signature = TensorSignature(3, 48)
    other_blueprint = AlgebraProgram(
        inputs={"base": signature, "residual": signature},
        nodes=(AlgebraNode("output", AlgebraOp.ADD, ("base", "residual")),),
        outputs=("output",),
    )
    donor = SOLP589Organism(_interfaces(), algebra_program=other_blueprint)
    with pytest.raises(ValueError, match="blueprint mismatch"):
        build_fresh_body_pair(
            checkpoint,
            _interfaces(),
            seed=801,
            interventions={HeritableComponent.RECYCLER: ControlMode.RESET},
            sol_donor=donor,
        )


def test_controlled_snapshot_never_introduces_unregistered_keys() -> None:
    torch.manual_seed(901)
    organism = SOLP589Organism(_interfaces())
    source = capture_component(organism, HeritableComponent.RESIDUAL_MEMORY)
    reset = capture_component(organism, HeritableComponent.RESIDUAL_MEMORY)
    controlled = controlled_snapshot(source, reset, ControlMode.SHUFFLED, seed=17)
    assert set(controlled.state) == set(source.state)
