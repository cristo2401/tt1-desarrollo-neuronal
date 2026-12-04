"""Specs inmutables: la identidad reproducible del sistema."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any

from neurodev.observability.hashing import canonical_sha256


class ModuleState(StrEnum):
    ACTIVE = "ACTIVE"


class StructuralAction(StrEnum):
    NOOP = "NOOP"


@dataclass(frozen=True, slots=True)
class ConnectionSpec:
    source_id: str
    target_id: str
    connection_type: str = "FORWARD"

    def __post_init__(self) -> None:
        if self.source_id == self.target_id:
            raise ValueError("self-connections are not allowed in Phase 1")


@dataclass(frozen=True, slots=True)
class ModuleSpec:
    module_id: str
    module_type: str
    input_shape: tuple[int, ...]
    output_shape: tuple[int, ...]
    activation: str | None = None
    parent_ids: tuple[str, ...] = ()
    child_ids: tuple[str, ...] = ()
    active: bool = True
    state: ModuleState = ModuleState.ACTIVE
    parameter_names: tuple[str, ...] = ()
    attributes: tuple[tuple[str, int | float | str | bool], ...] = ()

    def __post_init__(self) -> None:
        if not self.module_id:
            raise ValueError("module_id cannot be empty")
        if not self.module_type:
            raise ValueError("module_type cannot be empty")
        if any(dimension <= 0 for dimension in (*self.input_shape, *self.output_shape)):
            raise ValueError("module shapes must contain positive dimensions")
        if not self.active or self.state != ModuleState.ACTIVE:
            raise ValueError("Phase 1 only supports ACTIVE modules")

    @property
    def attribute_map(self) -> dict[str, int | float | str | bool]:
        return dict(self.attributes)


@dataclass(frozen=True, slots=True)
class ArchitectureSpec:
    architecture_id: str
    family: str
    input_shape: tuple[int, ...]
    output_shape: tuple[int, ...]
    modules: tuple[ModuleSpec, ...]
    connections: tuple[ConnectionSpec, ...]
    structural_action: StructuralAction = StructuralAction.NOOP
    schema_version: str = "1.0.0"

    def __post_init__(self) -> None:
        if not self.modules:
            raise ValueError("an architecture must contain at least one module")
        module_ids = [module.module_id for module in self.modules]
        if len(module_ids) != len(set(module_ids)):
            raise ValueError("module IDs must be unique")
        known = set(module_ids)
        for module in self.modules:
            unknown = (set(module.parent_ids) | set(module.child_ids)) - known
            if unknown:
                raise ValueError(f"module {module.module_id} references unknown IDs: {unknown}")
        for connection in self.connections:
            if connection.source_id not in known or connection.target_id not in known:
                raise ValueError("connections must reference existing modules")
        if self.structural_action != StructuralAction.NOOP:
            raise ValueError("Phase 1 only supports the NOOP structural action")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def architecture_hash(self) -> str:
        return canonical_sha256(self)


@dataclass(frozen=True, slots=True)
class TaskSpec:
    task_id: str
    family: str
    view: str
    train_split: str = "train"
    evaluation_splits: tuple[str, ...] = ("validation",)
    sealed_test_split: str = "sealed_test"
    class_pairs: tuple[tuple[int, int], ...] = ()
    split_hash: str | None = None
    dataset_hash: str | None = None

    def __post_init__(self) -> None:
        if self.train_split == self.sealed_test_split:
            raise ValueError("sealed_test cannot be used as a training split")
        flattened = [label for pair in self.class_pairs for label in pair]
        if len(flattened) != len(set(flattened)):
            raise ValueError("class pairs must not overlap")


@dataclass(frozen=True, slots=True)
class SeedSpec:
    python: int
    numpy: int
    torch_cpu: int
    torch_cuda: int
    dataloader: int


@dataclass(frozen=True, slots=True)
class OrganismSpec:
    organism_id: str
    architecture: ArchitectureSpec
    genome_kind: str = "NullGenome"
    regulator_kind: str = "IdentityRegulator"
    memory_kind: str = "EmptyMemory"
    diagnostics_kind: str = "InitialDiagnostics"

    def __post_init__(self) -> None:
        expected = ("NullGenome", "IdentityRegulator", "EmptyMemory")
        actual = (self.genome_kind, self.regulator_kind, self.memory_kind)
        if actual != expected:
            raise ValueError("Phase 1 requires NullGenome, IdentityRegulator and EmptyMemory")


@dataclass(frozen=True, slots=True)
class RunSpec:
    run_id: str
    experiment_id: str
    organism: OrganismSpec
    task: TaskSpec
    seeds: SeedSpec
    config_hash: str
    command: tuple[str, ...] = ()
    tags: tuple[str, ...] = field(default_factory=tuple)
    schema_version: str = "1.0.0"

    @property
    def identity_hash(self) -> str:
        return canonical_sha256(self)

