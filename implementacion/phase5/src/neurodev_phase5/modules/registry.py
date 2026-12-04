"""Registry versionado de módulos tipados y factories prefabricadas."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from torch import nn

from neurodev_phase5.modules.adapters import SpatialToSequenceAdapter
from neurodev_phase5.modules.primitives import (
    AttentionLite,
    Conv1DBlock,
    Conv2DBlock,
    GroupNormModule,
    GRULite,
    IdentityModule,
    LayerNormModule,
    MLPBlock,
    ModuleKind,
    ResidualBlock,
    StateCell,
)
from neurodev_phase5.modules.signatures import (
    CostProfile,
    ModuleSignature,
    ResetPolicy,
    StateSpec,
)
from neurodev_phase5.modules.tensor_spec import TensorLayout, TensorSpec


@dataclass(frozen=True, slots=True)
class TypedModuleSpec:
    module_id: str
    kind: ModuleKind
    signature: ModuleSignature
    config: tuple[tuple[str, int | float | str | bool], ...]
    lifecycle_state: str = "IMMATURE"
    trial_module: bool = False
    adapter: bool = False
    schema_version: str = "1.0.0"

    def config_dict(self) -> dict[str, int | float | str | bool]:
        return dict(self.config)

    def to_dict(self) -> dict[str, Any]:
        return {
            "module_id": self.module_id,
            "kind": self.kind.value,
            "signature": self.signature.to_dict(),
            "config": self.config,
            "lifecycle_state": self.lifecycle_state,
            "trial_module": self.trial_module,
            "adapter": self.adapter,
            "schema_version": self.schema_version,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> TypedModuleSpec:
        return cls(
            str(payload["module_id"]),
            ModuleKind(payload["kind"]),
            ModuleSignature.from_dict(payload["signature"]),
            tuple((str(key), value) for key, value in payload["config"]),
            str(payload["lifecycle_state"]),
            bool(payload["trial_module"]),
            bool(payload["adapter"]),
            str(payload["schema_version"]),
        )


class ModuleRegistry:
    schema_version = "1.0.0"

    def __init__(self) -> None:
        self.specs: dict[str, TypedModuleSpec] = {}

    def register(self, spec: TypedModuleSpec) -> None:
        if spec.module_id in self.specs:
            raise ValueError(f"duplicate module ID: {spec.module_id}")
        if spec.schema_version != self.schema_version:
            raise ValueError("module schema version mismatch")
        self.specs[spec.module_id] = spec

    def build(self, module_id: str) -> nn.Module:
        spec = self.specs[module_id]
        config = spec.config_dict()
        dimension = int(config.get("dimension", 16))
        if spec.kind is ModuleKind.IDENTITY:
            return IdentityModule()
        if spec.kind is ModuleKind.MLP:
            return MLPBlock(dimension, int(config.get("hidden", dimension * 2)))
        if spec.kind is ModuleKind.RESIDUAL:
            return ResidualBlock(dimension, int(config.get("hidden", dimension * 2)))
        if spec.kind in {ModuleKind.CONV1D, ModuleKind.TEMPORAL_CONV}:
            return Conv1DBlock(dimension, int(config.get("kernel_size", 3)))
        if spec.kind is ModuleKind.CONV2D:
            return Conv2DBlock(int(config.get("channels", dimension)))
        if spec.kind is ModuleKind.GRU_LITE:
            return GRULite(dimension, ResetPolicy(str(config["reset_policy"])))
        if spec.kind is ModuleKind.STATE_CELL:
            return StateCell(dimension, ResetPolicy(str(config["reset_policy"])))
        if spec.kind is ModuleKind.ATTENTION_LITE:
            return AttentionLite(dimension, int(config.get("heads", 2)))
        if spec.kind is ModuleKind.ADAPTER_SPATIAL_TO_SEQUENCE:
            return SpatialToSequenceAdapter(
                int(config["input_channels"]), int(config["output_dimension"])
            )
        if spec.kind is ModuleKind.LAYER_NORM:
            return LayerNormModule(dimension)
        if spec.kind is ModuleKind.GROUP_NORM:
            return GroupNormModule(int(config.get("channels", dimension)))
        raise ValueError(f"unsupported module kind: {spec.kind}")

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "specs": [self.specs[key].to_dict() for key in sorted(self.specs)],
        }

    @classmethod
    def from_state_dict(cls, payload: dict[str, Any]) -> ModuleRegistry:
        if payload["schema_version"] != cls.schema_version:
            raise ValueError("registry schema version mismatch")
        registry = cls()
        for item in payload["specs"]:
            registry.register(TypedModuleSpec.from_dict(item))
        return registry


def vector_module_spec(
    module_id: str,
    kind: ModuleKind,
    *,
    dimension: int = 16,
    hidden: int = 32,
    trial: bool = False,
) -> TypedModuleSpec:
    if kind not in {
        ModuleKind.IDENTITY,
        ModuleKind.MLP,
        ModuleKind.RESIDUAL,
        ModuleKind.LAYER_NORM,
    }:
        raise ValueError("kind is not a BD vector module")
    parameters = 0
    flops = dimension
    if kind in {ModuleKind.MLP, ModuleKind.RESIDUAL}:
        parameters = dimension * hidden + hidden + hidden * dimension + dimension
        flops = 2 * dimension * hidden
    elif kind is ModuleKind.LAYER_NORM:
        parameters = 2 * dimension
        flops = 5 * dimension
    spec = TensorSpec(TensorLayout.BD, (None, dimension))
    signature = ModuleSignature(
        spec, spec, None, False, False, False, CostProfile(parameters, flops, 4 * dimension)
    )
    return TypedModuleSpec(
        module_id,
        kind,
        signature,
        (("dimension", dimension), ("hidden", hidden)),
        trial_module=trial,
    )


def sequence_module_spec(
    module_id: str,
    kind: ModuleKind,
    *,
    dimension: int = 16,
    reset_policy: ResetPolicy = ResetPolicy.PER_SEQUENCE,
) -> TypedModuleSpec:
    if kind not in {
        ModuleKind.CONV1D,
        ModuleKind.TEMPORAL_CONV,
        ModuleKind.GRU_LITE,
        ModuleKind.STATE_CELL,
        ModuleKind.ATTENTION_LITE,
        ModuleKind.LAYER_NORM,
        ModuleKind.MLP,
        ModuleKind.RESIDUAL,
    }:
        raise ValueError("kind is not a BTD sequence module")
    stateful = kind in {ModuleKind.GRU_LITE, ModuleKind.STATE_CELL}
    state = StateSpec((1, None, dimension), reset_policy) if stateful else None
    parameters = {
        ModuleKind.CONV1D: dimension * dimension * 3 + dimension,
        ModuleKind.TEMPORAL_CONV: dimension * dimension * 3 + dimension,
        ModuleKind.GRU_LITE: 6 * dimension * dimension + 6 * dimension,
        ModuleKind.STATE_CELL: 2 * dimension * dimension + dimension,
        ModuleKind.ATTENTION_LITE: 4 * dimension * dimension + 4 * dimension,
        ModuleKind.LAYER_NORM: 2 * dimension,
        ModuleKind.MLP: 4 * dimension * dimension + 3 * dimension,
        ModuleKind.RESIDUAL: 4 * dimension * dimension + 5 * dimension,
    }[kind]
    tensor = TensorSpec(TensorLayout.BTD, (None, None, dimension), variable_axes=(0, 1))
    signature = ModuleSignature(
        tensor,
        tensor,
        state,
        stateful,
        kind in {ModuleKind.CONV1D, ModuleKind.TEMPORAL_CONV, ModuleKind.GRU_LITE},
        True,
        CostProfile(parameters, max(parameters * 2, 1), 4 * dimension),
    )
    return TypedModuleSpec(
        module_id,
        kind,
        signature,
        (("dimension", dimension), ("reset_policy", reset_policy.value)),
    )


def image_module_spec(
    module_id: str, kind: ModuleKind, *, channels: int = 8
) -> TypedModuleSpec:
    if kind not in {ModuleKind.CONV2D, ModuleKind.GROUP_NORM}:
        raise ValueError("kind is not a BCHW image module")
    tensor = TensorSpec(
        TensorLayout.BCHW,
        (None, channels, None, None),
        variable_axes=(0, 2, 3),
    )
    parameters = channels * channels * 9 + channels if kind is ModuleKind.CONV2D else 2 * channels
    signature = ModuleSignature(
        tensor,
        tensor,
        None,
        False,
        False,
        True,
        CostProfile(parameters, parameters * 2, 4 * channels),
    )
    return TypedModuleSpec(
        module_id,
        kind,
        signature,
        (("channels", channels), ("dimension", channels)),
    )


def spatial_sequence_adapter_spec(
    module_id: str, *, input_channels: int = 8, output_dimension: int = 16
) -> TypedModuleSpec:
    input_spec = TensorSpec(
        TensorLayout.BCHW,
        (None, input_channels, None, None),
        variable_axes=(0, 2, 3),
    )
    output_spec = TensorSpec(
        TensorLayout.BTD,
        (None, None, output_dimension),
        variable_axes=(0, 1),
    )
    parameters = input_channels * output_dimension + output_dimension
    signature = ModuleSignature(
        input_spec,
        output_spec,
        None,
        False,
        False,
        False,
        CostProfile(parameters, input_channels * output_dimension, 4 * output_dimension),
    )
    return TypedModuleSpec(
        module_id,
        ModuleKind.ADAPTER_SPATIAL_TO_SEQUENCE,
        signature,
        (("input_channels", input_channels), ("output_dimension", output_dimension)),
        adapter=True,
    )
