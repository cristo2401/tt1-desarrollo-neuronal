"""Identidad persistente para módulos, unidades y parámetros semánticos."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any

from neurodev.observability.hashing import canonical_sha256
from torch import nn


@dataclass(frozen=True, slots=True)
class ModuleIdentity:
    module_id: str
    module_type: str
    birth_architecture_version: int
    parent_module_ids: tuple[str, ...]
    current_shape: tuple[int, ...]
    active: bool
    parameter_roles: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class UnitIdentity:
    unit_id: str
    module_id: str
    parent_unit_id: str | None
    birth_mutation_id: str | None
    current_index: int
    status: str = "ACTIVE"


@dataclass(frozen=True, slots=True)
class ParameterIdentity:
    parameter_id: str
    module_id: str
    role: str
    tensor_version: int
    shape: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class ArchitectureSnapshot:
    architecture_version: int
    modules: tuple[ModuleIdentity, ...]
    units: tuple[UnitIdentity, ...]
    parameters: tuple[ParameterIdentity, ...]
    retired_unit_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def architecture_hash(self) -> str:
        return canonical_sha256(self)


def initial_snapshot(model: nn.Module, widenable: tuple[str, ...]) -> ArchitectureSnapshot:
    modules: list[ModuleIdentity] = []
    parameters: list[ParameterIdentity] = []
    units: list[UnitIdentity] = []
    for module_name, module in model.named_modules():
        if not module_name:
            continue
        direct_parameters = tuple(module.named_parameters(recurse=False))
        shape = tuple(next(iter(direct_parameters))[1].shape) if direct_parameters else ()
        modules.append(
            ModuleIdentity(
                module_id=module_name,
                module_type=type(module).__name__,
                birth_architecture_version=0,
                parent_module_ids=(),
                current_shape=shape,
                active=True,
                parameter_roles=tuple(name for name, _ in direct_parameters),
            )
        )
        for role, parameter in direct_parameters:
            parameters.append(
                ParameterIdentity(
                    parameter_id=f"{module_name}.{role}",
                    module_id=module_name,
                    role=role,
                    tensor_version=0,
                    shape=tuple(parameter.shape),
                )
            )
        if module_name in widenable:
            width = _module_width(module)
            units.extend(
                UnitIdentity(f"{module_name}.unit.{index:04d}", module_name, None, None, index)
                for index in range(width)
            )
    return ArchitectureSnapshot(0, tuple(modules), tuple(units), tuple(parameters))


def evolve_snapshot(
    previous: ArchitectureSnapshot,
    model: nn.Module,
    mutation_id: str,
    target_module_id: str | None,
    parent_indices: tuple[int, ...] = (),
    kept_indices: tuple[int, ...] | None = None,
) -> ArchitectureSnapshot:
    version = previous.architecture_version + 1
    previous_modules = {item.module_id: item for item in previous.modules}
    previous_params = {item.parameter_id: item for item in previous.parameters}
    modules: list[ModuleIdentity] = []
    parameters: list[ParameterIdentity] = []
    live_module_names: set[str] = set()
    for module_name, module in model.named_modules():
        if not module_name:
            continue
        live_module_names.add(module_name)
        direct_parameters = tuple(module.named_parameters(recurse=False))
        shape = tuple(next(iter(direct_parameters))[1].shape) if direct_parameters else ()
        old_module = previous_modules.get(module_name)
        modules.append(
            ModuleIdentity(
                module_id=module_name,
                module_type=type(module).__name__,
                birth_architecture_version=(
                    old_module.birth_architecture_version if old_module else version
                ),
                parent_module_ids=(old_module.module_id,) if old_module is not None else (),
                current_shape=shape,
                active=True,
                parameter_roles=tuple(name for name, _ in direct_parameters),
            )
        )
        for role, parameter in direct_parameters:
            parameter_id = f"{module_name}.{role}"
            old_parameter = previous_params.get(parameter_id)
            parameters.append(
                ParameterIdentity(
                    parameter_id=parameter_id,
                    module_id=module_name,
                    role=role,
                    tensor_version=(old_parameter.tensor_version + 1 if old_parameter else 0),
                    shape=tuple(parameter.shape),
                )
            )
    units = list(previous.units)
    retired = set(previous.retired_unit_ids)
    if target_module_id is not None:
        target_units = sorted(
            (
                unit
                for unit in units
                if unit.module_id == target_module_id and unit.status == "ACTIVE"
            ),
            key=lambda unit: unit.current_index,
        )
        other_units = [unit for unit in units if unit.module_id != target_module_id]
        historical_target_units = [
            unit for unit in units if unit.module_id == target_module_id and unit.status != "ACTIVE"
        ]
        if kept_indices is not None:
            kept = set(kept_indices)
            newly_retired = [unit for unit in target_units if unit.current_index not in kept]
            retired.update(unit.unit_id for unit in newly_retired)
            historical_target_units.extend(
                replace(unit, status="RETIRED") for unit in newly_retired
            )
            target_units = [
                replace(unit, current_index=new_index)
                for new_index, unit in enumerate(target_units)
                if unit.current_index in kept
            ]
        for offset, parent_index in enumerate(parent_indices):
            parent = target_units[parent_index]
            target_units.append(
                UnitIdentity(
                    unit_id=f"{target_module_id}.unit.{mutation_id}.{offset:04d}",
                    module_id=target_module_id,
                    parent_unit_id=parent.unit_id,
                    birth_mutation_id=mutation_id,
                    current_index=len(target_units),
                )
            )
        units = other_units + target_units + historical_target_units
    inactive_modules = [
        replace(module, active=False)
        for module in previous.modules
        if module.module_id not in live_module_names
    ]
    modules.extend(inactive_modules)
    return ArchitectureSnapshot(
        architecture_version=version,
        modules=tuple(modules),
        units=tuple(units),
        parameters=tuple(parameters),
        retired_unit_ids=tuple(sorted(retired)),
    )


def _module_width(module: nn.Module) -> int:
    if isinstance(module, nn.Linear):
        return module.out_features
    if isinstance(module, nn.Conv2d):
        return module.out_channels
    raise TypeError(f"module {type(module).__name__} has no widenable units")
