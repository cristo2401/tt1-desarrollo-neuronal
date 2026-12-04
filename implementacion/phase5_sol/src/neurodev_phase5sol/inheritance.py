"""Herencia causal explícita entre el paquete sensorial 5.89 y Phase 5-SOL."""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, cast

import torch
from torch import Tensor, nn

from neurodev_phase5sol.model import (
    InterfaceSpec,
    OrganismOutput,
    ThreeBranchPrimitiveOrganism,
)
from neurodev_phase5sol.primitives import AlgebraProgram, PrimitiveSource


class HeritableComponent(StrEnum):
    SENSOR_PACKAGE = "SENSOR_PACKAGE"
    RECYCLER = "RECYCLER"
    ALGEBRA_BLUEPRINT = "ALGEBRA_BLUEPRINT"
    RESIDUAL_MEMORY = "RESIDUAL_MEMORY"


class ControlMode(StrEnum):
    RESET = "RESET"
    MOMENT_MATCHED = "MOMENT_MATCHED"
    SHUFFLED = "SHUFFLED"


@dataclass(frozen=True, slots=True)
class ComponentRegistration:
    module_paths: tuple[str, ...]
    parameter_paths: tuple[str, ...] = ()
    requires_blueprint_match: bool = False


# Registro único y explícito. Campañas no seleccionan pesos mediante prefijos.
COMPONENT_REGISTRY: dict[HeritableComponent, ComponentRegistration] = {
    HeritableComponent.SENSOR_PACKAGE: ComponentRegistration(
        ("sensor_bridge.sensor",)
    ),
    HeritableComponent.RECYCLER: ComponentRegistration(
        (
            "core.recycler.norm",
            "core.recycler.qkv",
            "core.recycler.output",
            "core.recycler.compatibility_query",
            "core.recycler.compatibility_key",
            "core.recycler.reconstruction",
            "core.recycler.feedback",
            "core.recycler.continue_controller",
            "core.recycler.role_embedding",
            "core.recycler.layout_embedding",
            "core.recycler.source_embedding",
            "core.recycler.coord_projection",
        ),
        (
            "core.recycler.attention_gate",
            "core.recycler.feedback_gate",
        ),
        requires_blueprint_match=True,
    ),
    HeritableComponent.ALGEBRA_BLUEPRINT: ComponentRegistration(
        ("core.recycler.algebra",),
        requires_blueprint_match=True,
    ),
    HeritableComponent.RESIDUAL_MEMORY: ComponentRegistration(
        ("core.residual_memory",)
    ),
}


class _GenericLinearSensor(nn.Module):
    def __init__(self, input_features: int) -> None:
        super().__init__()
        self.projection = nn.Linear(input_features, 128)

    def forward(self, values: Tensor) -> Tensor:
        return cast(Tensor, self.projection(values).reshape(values.shape[0], 8, 16))


class _TemporalSensor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(9, 32, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(32, 32, 3, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(8),
        )
        self.projection = nn.Linear(32, 16)

    def forward(self, values: Tensor, spec: InterfaceSpec) -> Tensor:
        if spec.channels != 9 or spec.length is None:
            raise ValueError("5.89 temporal sensor requires 9-channel sequence geometry")
        sequence = values.reshape(values.shape[0], spec.length, 9).transpose(1, 2)
        encoded = self.network(sequence).transpose(1, 2)
        return cast(Tensor, self.projection(encoded))


class _VisionSensor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((2, 4)),
        )
        self.projection = nn.Linear(32, 16)

    def forward(self, values: Tensor, spec: InterfaceSpec) -> Tensor:
        if spec.height is None or spec.width is None:
            raise ValueError("5.89 vision sensor requires image geometry")
        image = values.reshape(
            values.shape[0], spec.channels, spec.height, spec.width
        )
        if spec.channels != 1:
            image = image.mean(dim=1, keepdim=True)
        encoded = self.network(image).flatten(2).transpose(1, 2)
        return cast(Tensor, self.projection(encoded))


class _RLSensor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Sequential(nn.Linear(6, 64), nn.GELU(), nn.Linear(64, 128))

    def forward(self, values: Tensor) -> Tensor:
        if values.shape[1] < 6:
            values = torch.nn.functional.pad(values, (0, 6 - values.shape[1]))
        if values.shape[1] != 6:
            raise ValueError("5.89 RL sensor supports at most six state features")
        return cast(Tensor, self.network(values).reshape(values.shape[0], 8, 16))


class P589SensorPackage(nn.Module):
    """Bridge exacto de `SafeGatedSensoryGenome.sensory_tokens` sin su core."""

    def __init__(self, interfaces: list[InterfaceSpec]) -> None:
        super().__init__()
        self.specs = {item.key: item for item in interfaces}
        self.linear = nn.ModuleDict(
            {item.key: _GenericLinearSensor(item.input_features) for item in interfaces}
        )
        self.modal = nn.ModuleDict(
            {
                "temporal": _TemporalSensor(),
                "vision": _VisionSensor(),
                "rl": _RLSensor(),
            }
        )
        self.gates = nn.ParameterDict(
            {
                item.key: nn.Parameter(torch.tensor(-2.5))
                for item in interfaces
                if item.source_type is not PrimitiveSource.LANGUAGE
            }
        )

    def forward(self, interface: str, values: Tensor) -> Tensor:
        spec = self.specs.get(interface)
        if spec is None:
            raise KeyError(f"unknown sensory interface {interface}")
        tokens = cast(Tensor, cast(_GenericLinearSensor, self.linear[interface])(values))
        if spec.source_type is PrimitiveSource.TEMPORAL:
            residual = cast(_TemporalSensor, self.modal["temporal"])(values, spec)
        elif spec.source_type is PrimitiveSource.VISION:
            residual = cast(_VisionSensor, self.modal["vision"])(values, spec)
        elif spec.source_type is PrimitiveSource.CONTROL:
            residual = cast(_RLSensor, self.modal["rl"])(values)
        else:
            return tokens
        return cast(Tensor, tokens + torch.sigmoid(self.gates[interface]) * residual)


class P589CommonSubstrate(nn.Module):
    """Encoder 5.89 copiado por igual a ambos brazos; nunca es el tratamiento."""

    def __init__(self) -> None:
        super().__init__()
        self.memory_slots = nn.Parameter(torch.empty(8, 48))
        self.attention_gate = nn.Parameter(torch.tensor(-0.5))
        self.residual_gate = nn.Parameter(torch.tensor(-1.0))
        self.input_projection = nn.Linear(16, 48)
        self.pre_norm = nn.LayerNorm(48)
        self.attention = nn.MultiheadAttention(48, 4, batch_first=True, dropout=0.0)
        self.adapter_norm = nn.LayerNorm(48)
        self.adapter_down = nn.Linear(48, 8, bias=False)
        self.adapter_up = nn.Linear(8, 48, bias=False)
        self.residual_norm = nn.LayerNorm(48)
        self.residual_up = nn.Linear(48, 96)
        self.residual_down = nn.Linear(96, 48)
        nn.init.normal_(self.memory_slots, mean=0.0, std=0.02)
        nn.init.zeros_(self.adapter_up.weight)
        nn.init.zeros_(self.residual_down.weight)
        nn.init.zeros_(self.residual_down.bias)

    def forward(self, inputs: Tensor) -> Tensor:
        encoded = torch.nn.functional.gelu(self.input_projection(inputs))
        normalized = cast(Tensor, self.pre_norm(encoded))
        slots = self.memory_slots.unsqueeze(0).expand(encoded.shape[0], -1, -1)
        context = torch.cat((normalized, slots), dim=1)
        attended, _ = self.attention(
            normalized, context, context, need_weights=False
        )
        attended = encoded + torch.sigmoid(self.attention_gate) * attended
        adapter_input = cast(Tensor, self.adapter_norm(attended))
        adapter = self.adapter_up(
            torch.nn.functional.gelu(self.adapter_down(adapter_input))
        )
        residual_input = cast(Tensor, self.residual_norm(attended + adapter))
        residual = self.residual_down(
            torch.nn.functional.gelu(self.residual_up(residual_input))
        )
        return cast(Tensor, attended + adapter + torch.sigmoid(self.residual_gate) * residual)


class P589SensoryBridge(nn.Module):
    def __init__(self, interfaces: list[InterfaceSpec]) -> None:
        super().__init__()
        self.sensor = P589SensorPackage(interfaces)
        self.substrate = P589CommonSubstrate()

    def forward(self, interface: str, inputs: Tensor) -> Tensor:
        return cast(Tensor, self.substrate(self.sensor(interface, inputs)))


class SOLP589Organism(nn.Module):
    """Wrapper sin duplicar la rama C fallback del core SOL."""

    def __init__(
        self,
        interfaces: list[InterfaceSpec],
        *,
        algebra_program: AlgebraProgram | None = None,
    ) -> None:
        super().__init__()
        self.interfaces = {item.key: item for item in interfaces}
        self.core = ThreeBranchPrimitiveOrganism(
            interfaces,
            algebra_program=algebra_program,
            external_pattern_interfaces=set(self.interfaces),
        )
        self.sensor_bridge = P589SensoryBridge(interfaces)
        for parameter in self.sensor_bridge.substrate.parameters():
            parameter.requires_grad_(False)
        self.optimizer_state_loaded = False
        self.replay_items_loaded = 0

    def forward(
        self,
        interface: str,
        inputs: Tensor,
        *,
        allow_memory_write: bool = False,
    ) -> OrganismOutput:
        patterns = self.sensor_bridge(interface, inputs)
        return cast(
            OrganismOutput,
            self.core(
                interface,
                inputs,
                allow_memory_write=allow_memory_write,
                pattern_override=patterns,
            ),
        )


@dataclass(frozen=True, slots=True)
class ComponentSnapshot:
    component: HeritableComponent
    state: dict[str, Tensor]
    metadata: dict[str, str]


@dataclass(frozen=True, slots=True)
class LoadedP589:
    sensor_package: ComponentSnapshot
    common_substrate: dict[str, Tensor]
    checkpoint_schema: str


@dataclass(frozen=True, slots=True)
class FreshBodyAudit:
    seed: int
    interventions: dict[str, str]
    authorized_difference_keys: tuple[str, ...]
    nonheritable_hash: str
    adapters_heads_fresh_and_paired: bool
    optimizer_reset: bool
    replay_reset: bool
    recycle_state_reset_unless_treated: bool
    common_substrate_paired_not_attributed: bool


@dataclass(frozen=True, slots=True)
class FreshBodyPair:
    inherited: SOLP589Organism
    control: SOLP589Organism
    audit: FreshBodyAudit


def load_p589_lifetime_checkpoint(
    path: Path, template: SOLP589Organism
) -> LoadedP589:
    raw = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(raw, dict) or raw.get("schema") != "phase5.89-checkpoint-v1":
        raise ValueError("unsupported Phase 5.89 lifetime checkpoint")
    payload = cast(dict[str, Any], raw)
    raw_state = payload.get("model_state_dict")
    if not isinstance(raw_state, Mapping):
        raise TypeError("Phase 5.89 checkpoint has no model_state_dict")
    source = cast(Mapping[str, Tensor], raw_state)
    sensor_state: dict[str, Tensor] = {}
    registration = COMPONENT_REGISTRY[HeritableComponent.SENSOR_PACKAGE]
    module_path = registration.module_paths[0]
    target_sensor = template.sensor_bridge.sensor.state_dict()
    for local_name, target in target_sensor.items():
        source_name = f"genome.{local_name}"
        sensor_state[f"{module_path}.{local_name}"] = _checked_clone(
            source, source_name, target
        )
    substrate_state: dict[str, Tensor] = {}
    for local_name, target in template.sensor_bridge.substrate.state_dict().items():
        source_name = f"genome.substrate.encoder.{local_name}"
        substrate_state[local_name] = _checked_clone(source, source_name, target)
    snapshot = ComponentSnapshot(
        HeritableComponent.SENSOR_PACKAGE,
        sensor_state,
        {"source": "phase5.89", "attribution": "linear+modal+family_gates_only"},
    )
    return LoadedP589(snapshot, substrate_state, cast(str, payload["schema"]))


def capture_component(
    organism: SOLP589Organism, component: HeritableComponent
) -> ComponentSnapshot:
    registration = COMPONENT_REGISTRY[component]
    state: dict[str, Tensor] = {}
    for module_path in registration.module_paths:
        module = _resolve_module(organism, module_path)
        for local_name, value in module.state_dict().items():
            state[f"{module_path}.{local_name}"] = value.detach().cpu().clone()
    for parameter_path in registration.parameter_paths:
        parameter = _resolve_parameter(organism, parameter_path)
        state[parameter_path] = parameter.detach().cpu().clone()
    metadata: dict[str, str] = {}
    if registration.requires_blueprint_match:
        metadata["algebra_blueprint_hash"] = organism.core.recycler.algebra_blueprint_hash
        metadata["algebra_blueprint_json"] = organism.core.recycler.algebra_blueprint_json
    return ComponentSnapshot(component, state, metadata)


def component_sha256(snapshot: ComponentSnapshot) -> str:
    digest = hashlib.sha256()
    digest.update(snapshot.component.value.encode())
    for key, value in sorted(snapshot.state.items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(key.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(json.dumps(list(tensor.shape), separators=(",", ":")).encode())
        digest.update(tensor.numpy().tobytes())
    for key, metadata_value in sorted(snapshot.metadata.items()):
        digest.update(key.encode())
        digest.update(metadata_value.encode())
    return digest.hexdigest()


def apply_component_snapshot(
    organism: SOLP589Organism, snapshot: ComponentSnapshot
) -> None:
    registration = COMPONENT_REGISTRY[snapshot.component]
    if registration.requires_blueprint_match:
        expected = organism.core.recycler.algebra_blueprint_hash
        if snapshot.metadata.get("algebra_blueprint_hash") != expected:
            raise ValueError("algebra blueprint mismatch for inherited component")
    expected_keys = _component_keys(organism, snapshot.component)
    if set(snapshot.state) != expected_keys:
        raise ValueError("component snapshot does not match the explicit registry")
    for module_path in registration.module_paths:
        module = _resolve_module(organism, module_path)
        current = module.state_dict()
        replacement = {
            local_name: snapshot.state[f"{module_path}.{local_name}"].to(
                device=value.device, dtype=value.dtype
            )
            for local_name, value in current.items()
        }
        module.load_state_dict(replacement, strict=True)
    with torch.no_grad():
        for parameter_path in registration.parameter_paths:
            target = _resolve_parameter(organism, parameter_path)
            target.copy_(
                snapshot.state[parameter_path].to(
                    device=target.device, dtype=target.dtype
                )
            )


def controlled_snapshot(
    source: ComponentSnapshot,
    reset_target: ComponentSnapshot,
    mode: ControlMode,
    *,
    seed: int,
) -> ComponentSnapshot:
    if source.component is not reset_target.component:
        raise ValueError("source and reset snapshots refer to different components")
    if set(source.state) != set(reset_target.state):
        raise ValueError("source and reset snapshots have different registries")
    if mode is ControlMode.RESET:
        state = {key: value.clone() for key, value in reset_target.state.items()}
    else:
        state = _randomized_state(source.state, reset_target.state, mode, seed)
    return ComponentSnapshot(source.component, state, dict(source.metadata))


def build_fresh_body_pair(
    checkpoint_589: Path,
    interfaces: list[InterfaceSpec],
    *,
    seed: int,
    interventions: Mapping[HeritableComponent, ControlMode],
    sol_donor: SOLP589Organism | None = None,
) -> FreshBodyPair:
    """Crea brazos idénticos y modifica sólo componentes registrados."""

    with torch.random.fork_rng():
        torch.manual_seed(seed)
        base = SOLP589Organism(interfaces)
    inherited = copy.deepcopy(base)
    control = copy.deepcopy(base)
    loaded = load_p589_lifetime_checkpoint(checkpoint_589, base)
    inherited.sensor_bridge.substrate.load_state_dict(loaded.common_substrate, strict=True)
    control.sensor_bridge.substrate.load_state_dict(loaded.common_substrate, strict=True)

    for index, (component, mode) in enumerate(
        sorted(interventions.items(), key=lambda item: item[0].value)
    ):
        if component is HeritableComponent.SENSOR_PACKAGE:
            source = loaded.sensor_package
        else:
            if sol_donor is None:
                raise ValueError(f"{component.value} inheritance requires a SOL donor")
            source = capture_component(sol_donor, component)
        reset = capture_component(control, component)
        apply_component_snapshot(inherited, source)
        apply_component_snapshot(
            control,
            controlled_snapshot(source, reset, mode, seed=seed + 104_729 * (index + 1)),
        )

    authorized = set().union(
        *(_component_keys(inherited, component) for component in interventions)
    ) if interventions else set()
    differences = _state_differences(inherited, control)
    unauthorized = differences - authorized
    if unauthorized:
        raise RuntimeError(
            "fresh-body pair changed unregistered state: " + ", ".join(sorted(unauthorized))
        )
    nonheritable_hash = _selected_state_sha256(inherited.state_dict(), exclude=authorized)
    if nonheritable_hash != _selected_state_sha256(control.state_dict(), exclude=authorized):
        raise RuntimeError("non-heritable state differs between fresh-body arms")
    audit = FreshBodyAudit(
        seed=seed,
        interventions={key.value: value.value for key, value in interventions.items()},
        authorized_difference_keys=tuple(sorted(differences)),
        nonheritable_hash=nonheritable_hash,
        adapters_heads_fresh_and_paired=True,
        optimizer_reset=not inherited.optimizer_state_loaded and not control.optimizer_state_loaded,
        replay_reset=inherited.replay_items_loaded == control.replay_items_loaded == 0,
        recycle_state_reset_unless_treated=(
            HeritableComponent.RECYCLER in interventions
            or component_sha256(capture_component(inherited, HeritableComponent.RECYCLER))
            == component_sha256(capture_component(control, HeritableComponent.RECYCLER))
        ),
        common_substrate_paired_not_attributed=(
            _module_sha256(inherited.sensor_bridge.substrate)
            == _module_sha256(control.sensor_bridge.substrate)
        ),
    )
    return FreshBodyPair(inherited, control, audit)


def _randomized_state(
    source: Mapping[str, Tensor],
    reset: Mapping[str, Tensor],
    mode: ControlMode,
    seed: int,
) -> dict[str, Tensor]:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    floating_keys = [key for key in sorted(source) if source[key].is_floating_point()]
    flattened = torch.cat([source[key].detach().cpu().float().flatten() for key in floating_keys])
    if mode is ControlMode.SHUFFLED:
        randomized = flattened[torch.randperm(len(flattened), generator=generator)]
    elif mode is ControlMode.MOMENT_MATCHED:
        mean = flattened.mean()
        std = flattened.std(unbiased=False)
        noise = torch.randn(len(flattened), generator=generator)
        noise = (noise - noise.mean()) / noise.std(unbiased=False).clamp_min(1e-8)
        randomized = mean + std * noise
    else:
        raise AssertionError(f"unhandled control mode {mode.value}")
    result = {key: value.clone() for key, value in reset.items()}
    offset = 0
    for key in floating_keys:
        source_tensor = source[key]
        count = source_tensor.numel()
        result[key] = randomized[offset : offset + count].reshape(source_tensor.shape).to(
            dtype=source_tensor.dtype
        )
        offset += count
    return result


def _component_keys(
    organism: SOLP589Organism, component: HeritableComponent
) -> set[str]:
    registration = COMPONENT_REGISTRY[component]
    keys = set(registration.parameter_paths)
    for module_path in registration.module_paths:
        module = _resolve_module(organism, module_path)
        keys.update(f"{module_path}.{name}" for name in module.state_dict())
    return keys


def _resolve_module(root: nn.Module, path: str) -> nn.Module:
    current: object = root
    for item in path.split("."):
        current = getattr(current, item)
    if not isinstance(current, nn.Module):
        raise TypeError(f"registered path {path} is not a module")
    return current


def _resolve_parameter(root: nn.Module, path: str) -> nn.Parameter:
    parent_path, name = path.rsplit(".", 1)
    parent = _resolve_module(root, parent_path)
    value = getattr(parent, name)
    if not isinstance(value, nn.Parameter):
        raise TypeError(f"registered path {path} is not a parameter")
    return value


def _checked_clone(
    source: Mapping[str, Tensor], name: str, target: Tensor
) -> Tensor:
    value = source.get(name)
    if value is None:
        raise ValueError(f"Phase 5.89 checkpoint is missing {name}")
    if value.shape != target.shape:
        raise ValueError(f"Phase 5.89 checkpoint shape mismatch for {name}")
    return value.detach().cpu().to(dtype=target.dtype).clone()


def _state_differences(left: nn.Module, right: nn.Module) -> set[str]:
    left_state = left.state_dict()
    right_state = right.state_dict()
    if set(left_state) != set(right_state):
        raise RuntimeError("fresh-body arms have different state schemas")
    return {key for key in left_state if not torch.equal(left_state[key], right_state[key])}


def _selected_state_sha256(
    state: Mapping[str, Tensor], *, exclude: set[str]
) -> str:
    digest = hashlib.sha256()
    for key, value in sorted(state.items()):
        if key in exclude:
            continue
        tensor = value.detach().cpu().contiguous()
        digest.update(key.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _module_sha256(module: nn.Module) -> str:
    return _selected_state_sha256(module.state_dict(), exclude=set())
