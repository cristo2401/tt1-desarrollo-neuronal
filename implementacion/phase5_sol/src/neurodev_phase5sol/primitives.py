"""Primitivas tipadas y una DSL algebraica pequena para Phase 5-SOL."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import IntEnum, StrEnum
from typing import cast

import torch
from torch import Tensor, nn


class PrimitiveRole(IntEnum):
    PHENOTYPE = 0
    PATTERN = 1
    RESIDUAL_MEMORY = 2


class PrimitiveLayout(IntEnum):
    SET = 0
    SEQUENCE = 1
    GRID = 2


class PrimitiveSource(IntEnum):
    """Tipo modal, intencionalmente sin identificadores de familia/dataset."""

    LANGUAGE = 0
    TEMPORAL = 1
    VISION = 2
    CONTROL = 3
    MEMORY = 4


@dataclass(frozen=True, slots=True)
class PrimitiveBatch:
    """Banco tensorial de primitivas con metadatos sin identidad de familia."""

    values: Tensor
    valid: Tensor
    role: Tensor
    layout: Tensor
    coords: Tensor
    source_type: Tensor
    reliability: Tensor

    def __post_init__(self) -> None:
        if self.values.ndim != 3 or not self.values.is_floating_point():
            raise ValueError("values must be a floating [batch, tokens, dimension] tensor")
        batch, tokens, _ = self.values.shape
        if batch < 1 or tokens < 1 or self.values.shape[-1] < 1:
            raise ValueError("PrimitiveBatch dimensions must be positive")
        _require_shape(self.valid, (batch, tokens), "valid")
        if self.valid.dtype is not torch.bool:
            raise TypeError("valid must use torch.bool")
        for name, tensor, enum_type in (
            ("role", self.role, PrimitiveRole),
            ("layout", self.layout, PrimitiveLayout),
            ("source_type", self.source_type, PrimitiveSource),
        ):
            _require_shape(tensor, (batch, tokens), name)
            if tensor.dtype is not torch.long:
                raise TypeError(f"{name} must use torch.long")
            _validate_enum_codes(tensor, enum_type, name)
        _require_shape(self.coords, (batch, tokens, 2), "coords")
        _require_shape(self.reliability, (batch, tokens, 1), "reliability")
        if not self.coords.is_floating_point() or not self.reliability.is_floating_point():
            raise TypeError("coords and reliability must be floating tensors")
        tensors = (
            self.valid,
            self.role,
            self.layout,
            self.coords,
            self.source_type,
            self.reliability,
        )
        if any(tensor.device != self.values.device for tensor in tensors):
            raise ValueError("all PrimitiveBatch tensors must share a device")
        if not bool(torch.isfinite(self.values).all()):
            raise ValueError("values must be finite")
        if not bool(torch.isfinite(self.coords).all()):
            raise ValueError("coords must be finite")
        if not bool(torch.isfinite(self.reliability).all()):
            raise ValueError("reliability must be finite")
        if bool(((self.reliability < 0.0) | (self.reliability > 1.0)).any()):
            raise ValueError("reliability must be in [0, 1]")
        if bool((self.reliability.squeeze(-1)[~self.valid] != 0.0).any()):
            raise ValueError("invalid primitives must have zero reliability")
        if not bool(self.valid.any(dim=1).all()):
            raise ValueError("every sample must contain at least one valid primitive")

    @property
    def batch_size(self) -> int:
        return int(self.values.shape[0])

    @property
    def token_count(self) -> int:
        return int(self.values.shape[1])

    @property
    def dimension(self) -> int:
        return int(self.values.shape[2])

    def masked_mean(self, values: Tensor | None = None) -> Tensor:
        selected = self.values if values is None else values
        if selected.shape != self.values.shape:
            raise ValueError("masked_mean values must match PrimitiveBatch.values")
        weights = self.valid.unsqueeze(-1).to(dtype=selected.dtype)
        denominator = weights.sum(dim=1).clamp_min(1.0)
        return (selected * weights).sum(dim=1) / denominator

    def with_values(self, values: Tensor) -> PrimitiveBatch:
        return PrimitiveBatch(
            values,
            self.valid,
            self.role,
            self.layout,
            self.coords,
            self.source_type,
            self.reliability,
        )

    def to(self, device: torch.device | str) -> PrimitiveBatch:
        return PrimitiveBatch(
            self.values.to(device),
            self.valid.to(device),
            self.role.to(device),
            self.layout.to(device),
            self.coords.to(device),
            self.source_type.to(device),
            self.reliability.to(device),
        )

    @classmethod
    def concatenate(cls, batches: Sequence[PrimitiveBatch]) -> PrimitiveBatch:
        if not batches:
            raise ValueError("at least one PrimitiveBatch is required")
        first = batches[0]
        if any(
            batch.batch_size != first.batch_size
            or batch.dimension != first.dimension
            or batch.values.device != first.values.device
            or batch.values.dtype != first.values.dtype
            for batch in batches
        ):
            raise ValueError("PrimitiveBatch concatenation requires matching batch/dimension/device")
        return cls(
            torch.cat([batch.values for batch in batches], dim=1),
            torch.cat([batch.valid for batch in batches], dim=1),
            torch.cat([batch.role for batch in batches], dim=1),
            torch.cat([batch.layout for batch in batches], dim=1),
            torch.cat([batch.coords for batch in batches], dim=1),
            torch.cat([batch.source_type for batch in batches], dim=1),
            torch.cat([batch.reliability for batch in batches], dim=1),
        )


def primitive_batch(
    values: Tensor,
    *,
    role: PrimitiveRole,
    layout: PrimitiveLayout,
    source_type: PrimitiveSource,
    valid: Tensor | None = None,
    coords: Tensor | None = None,
    reliability: Tensor | None = None,
) -> PrimitiveBatch:
    """Crea metadatos homogéneos para una salida de rama."""

    if values.ndim != 3:
        raise ValueError("values must be rank three")
    batch, tokens, _ = values.shape
    device = values.device
    valid_tensor = (
        torch.ones((batch, tokens), dtype=torch.bool, device=device)
        if valid is None
        else valid
    )
    coords_tensor = (
        _default_coords(batch, tokens, layout, values)
        if coords is None
        else coords
    )
    reliability_tensor = (
        valid_tensor.unsqueeze(-1).to(dtype=values.dtype)
        if reliability is None
        else reliability
    )
    return PrimitiveBatch(
        values=values,
        valid=valid_tensor,
        role=torch.full((batch, tokens), int(role), dtype=torch.long, device=device),
        layout=torch.full((batch, tokens), int(layout), dtype=torch.long, device=device),
        coords=coords_tensor,
        source_type=torch.full(
            (batch, tokens), int(source_type), dtype=torch.long, device=device
        ),
        reliability=reliability_tensor,
    )


class AlgebraOp(StrEnum):
    IDENTITY = "IDENTITY"
    PROJECT = "PROJECT"
    ADD = "ADD"
    MULTIPLY = "MULTIPLY"
    SIGMOID = "SIGMOID"
    TANH = "TANH"
    SOFTMAX = "SOFTMAX"
    NORM = "NORM"
    GATED_ADD = "GATED_ADD"


@dataclass(frozen=True, slots=True)
class TensorSignature:
    rank: int
    dimension: int

    def __post_init__(self) -> None:
        if self.rank < 2 or self.dimension < 1:
            raise ValueError("tensor signatures require rank >= 2 and positive dimension")


@dataclass(frozen=True, slots=True)
class AlgebraNode:
    name: str
    op: AlgebraOp
    inputs: tuple[str, ...]
    output_dimension: int | None = None
    axis: int = -1
    zero_init: bool = False
    gate_init: float = -2.5

    def __post_init__(self) -> None:
        if not self.name or not self.name.isidentifier():
            raise ValueError("node name must be a non-empty identifier")
        if not all(name and name.isidentifier() for name in self.inputs):
            raise ValueError("node inputs must be identifiers")
        if self.output_dimension is not None and self.output_dimension < 1:
            raise ValueError("output_dimension must be positive")
        if not math.isfinite(self.gate_init):
            raise ValueError("gate_init must be finite")

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "op": self.op.value,
            "inputs": list(self.inputs),
            "output_dimension": self.output_dimension,
            "axis": self.axis,
            "zero_init": self.zero_init,
            "gate_init": self.gate_init,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> AlgebraNode:
        return cls(
            name=_string(payload.get("name"), "name"),
            op=AlgebraOp(_string(payload.get("op"), "op")),
            inputs=_string_tuple(payload.get("inputs"), "inputs"),
            output_dimension=_optional_int(
                payload.get("output_dimension"), "output_dimension"
            ),
            axis=_int(payload.get("axis", -1), "axis"),
            zero_init=_bool(payload.get("zero_init", False), "zero_init"),
            gate_init=_float(payload.get("gate_init", -2.5), "gate_init"),
        )


@dataclass(frozen=True, slots=True)
class AlgebraProgram:
    inputs: dict[str, TensorSignature]
    nodes: tuple[AlgebraNode, ...]
    outputs: tuple[str, ...]
    max_depth: int = 8
    max_nodes: int = 32
    max_parameters: int = 100_000

    def __post_init__(self) -> None:
        if not self.inputs or not all(name.isidentifier() for name in self.inputs):
            raise ValueError("program inputs must be non-empty identifiers")
        if not self.outputs:
            raise ValueError("program requires at least one output")
        if self.max_depth < 1 or self.max_nodes < 1 or self.max_parameters < 0:
            raise ValueError("program budgets are invalid")
        if len(self.nodes) > self.max_nodes:
            raise ValueError("algebra node budget exceeded")
        names = [node.name for node in self.nodes]
        if len(set(names)) != len(names) or set(names) & set(self.inputs):
            raise ValueError("algebra names must be globally unique")
        signatures, topology, depth, parameters = _analyze_program(self)
        del signatures, topology
        if depth > self.max_depth:
            raise ValueError("algebra depth budget exceeded")
        if parameters > self.max_parameters:
            raise ValueError("algebra parameter budget exceeded")

    @property
    def signatures(self) -> dict[str, TensorSignature]:
        signatures, _, _, _ = _analyze_program(self)
        return signatures

    @property
    def topology(self) -> tuple[str, ...]:
        _, topology, _, _ = _analyze_program(self)
        return topology

    @property
    def parameter_count(self) -> int:
        _, _, _, parameters = _analyze_program(self)
        return parameters

    def compile(self) -> CompiledAlgebraProgram:
        return CompiledAlgebraProgram(self)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "phase5-sol-algebra-v1",
            "inputs": {
                name: {"rank": signature.rank, "dimension": signature.dimension}
                for name, signature in sorted(self.inputs.items())
            },
            "nodes": [node.to_dict() for node in self.nodes],
            "outputs": list(self.outputs),
            "max_depth": self.max_depth,
            "max_nodes": self.max_nodes,
            "max_parameters": self.max_parameters,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> AlgebraProgram:
        raw_inputs = _mapping(payload.get("inputs"), "inputs")
        inputs: dict[str, TensorSignature] = {}
        for name, raw_signature in raw_inputs.items():
            signature = _mapping(raw_signature, f"inputs.{name}")
            inputs[name] = TensorSignature(
                _int(signature.get("rank"), f"inputs.{name}.rank"),
                _int(signature.get("dimension"), f"inputs.{name}.dimension"),
            )
        raw_nodes = _list(payload.get("nodes"), "nodes")
        nodes = tuple(
            AlgebraNode.from_dict(_mapping(item, "nodes[]")) for item in raw_nodes
        )
        return cls(
            inputs=inputs,
            nodes=nodes,
            outputs=_string_tuple(payload.get("outputs"), "outputs"),
            max_depth=_int(payload.get("max_depth", 8), "max_depth"),
            max_nodes=_int(payload.get("max_nodes", 32), "max_nodes"),
            max_parameters=_int(payload.get("max_parameters", 100_000), "max_parameters"),
        )

    @classmethod
    def from_json(cls, payload: str) -> AlgebraProgram:
        raw = json.loads(payload)
        return cls.from_dict(_mapping(raw, "program"))


class CompiledAlgebraProgram(nn.Module):
    """Ejecucion torch del DAG ya validado; no admite nodos dinamicos."""

    def __init__(self, program: AlgebraProgram) -> None:
        super().__init__()
        self.program = program
        self._nodes = {node.name: node for node in program.nodes}
        self.projections = nn.ModuleDict()
        self.gates = nn.ParameterDict()
        signatures = program.signatures
        for node in program.nodes:
            if node.op is AlgebraOp.PROJECT:
                source = signatures[node.inputs[0]]
                target = signatures[node.name]
                projection = nn.Linear(source.dimension, target.dimension)
                if node.zero_init:
                    nn.init.zeros_(projection.weight)
                    nn.init.zeros_(projection.bias)
                self.projections[node.name] = projection
            elif node.op is AlgebraOp.GATED_ADD:
                self.gates[node.name] = nn.Parameter(torch.tensor(node.gate_init))

    def forward(self, inputs: Mapping[str, Tensor]) -> dict[str, Tensor]:
        if set(inputs) != set(self.program.inputs):
            raise ValueError("algebra runtime inputs do not match the program signature")
        values: dict[str, Tensor] = {}
        for name, signature in self.program.inputs.items():
            value = inputs[name]
            if value.ndim != signature.rank or value.shape[-1] != signature.dimension:
                raise ValueError(f"runtime input {name} violates its tensor signature")
            if not value.is_floating_point() or not bool(torch.isfinite(value).all()):
                raise ValueError(f"runtime input {name} must be finite and floating")
            values[name] = value
        for name in self.program.topology:
            node = self._nodes[name]
            arguments = tuple(values[source] for source in node.inputs)
            values[name] = self._execute(node, arguments)
        return {name: values[name] for name in self.program.outputs}

    def _execute(self, node: AlgebraNode, arguments: tuple[Tensor, ...]) -> Tensor:
        if node.op is AlgebraOp.IDENTITY:
            return arguments[0]
        if node.op is AlgebraOp.PROJECT:
            return cast(Tensor, self.projections[node.name](arguments[0]))
        if node.op is AlgebraOp.ADD:
            _require_equal_runtime_shapes(node, arguments)
            return arguments[0] + arguments[1]
        if node.op is AlgebraOp.MULTIPLY:
            _require_equal_runtime_shapes(node, arguments)
            return arguments[0] * arguments[1]
        if node.op is AlgebraOp.SIGMOID:
            return torch.sigmoid(arguments[0])
        if node.op is AlgebraOp.TANH:
            return torch.tanh(arguments[0])
        if node.op is AlgebraOp.SOFTMAX:
            return torch.softmax(arguments[0], dim=node.axis)
        if node.op is AlgebraOp.NORM:
            return torch.nn.functional.layer_norm(arguments[0], (arguments[0].shape[-1],))
        if node.op is AlgebraOp.GATED_ADD:
            _require_equal_runtime_shapes(node, arguments)
            return arguments[0] + torch.sigmoid(self.gates[node.name]) * arguments[1]
        raise AssertionError(f"unhandled algebra op {node.op.value}")


def reference_gated_residual_program(dimension: int = 48) -> AlgebraProgram:
    """Programa neutral: `base + gate * Project(residual)` con Project a cero."""

    signature = TensorSignature(rank=3, dimension=dimension)
    return AlgebraProgram(
        inputs={"base": signature, "residual": signature},
        nodes=(
            AlgebraNode(
                "residual_projection",
                AlgebraOp.PROJECT,
                ("residual",),
                output_dimension=dimension,
                zero_init=True,
            ),
            AlgebraNode(
                "output",
                AlgebraOp.GATED_ADD,
                ("base", "residual_projection"),
                gate_init=-2.5,
            ),
        ),
        outputs=("output",),
    )


def _analyze_program(
    program: AlgebraProgram,
) -> tuple[dict[str, TensorSignature], tuple[str, ...], int, int]:
    node_by_name = {node.name: node for node in program.nodes}
    signatures = dict(program.inputs)
    depths = dict.fromkeys(program.inputs, 0)
    topology: list[str] = []
    visiting: set[str] = set()

    def visit(name: str) -> TensorSignature:
        if name in signatures:
            return signatures[name]
        if name in visiting:
            raise ValueError("algebra graph contains a cycle")
        node = node_by_name.get(name)
        if node is None:
            raise ValueError(f"algebra references unknown value {name}")
        visiting.add(name)
        input_signatures = tuple(visit(source) for source in node.inputs)
        signature = _infer_signature(node, input_signatures)
        depths[name] = 1 + max(depths[source] for source in node.inputs)
        signatures[name] = signature
        visiting.remove(name)
        topology.append(name)
        return signature

    for output in program.outputs:
        visit(output)
    if set(node_by_name) != set(topology):
        unused = sorted(set(node_by_name) - set(topology))
        raise ValueError(f"algebra contains unreachable nodes: {', '.join(unused)}")
    parameters = 0
    for name in topology:
        node = node_by_name[name]
        if node.op is AlgebraOp.PROJECT:
            source = signatures[node.inputs[0]]
            parameters += source.dimension * signatures[name].dimension + signatures[name].dimension
        elif node.op is AlgebraOp.GATED_ADD:
            parameters += 1
    return signatures, tuple(topology), max(depths.values()), parameters


def _infer_signature(
    node: AlgebraNode, inputs: tuple[TensorSignature, ...]
) -> TensorSignature:
    unary = {
        AlgebraOp.IDENTITY,
        AlgebraOp.SIGMOID,
        AlgebraOp.TANH,
        AlgebraOp.SOFTMAX,
        AlgebraOp.NORM,
    }
    binary = {AlgebraOp.ADD, AlgebraOp.MULTIPLY, AlgebraOp.GATED_ADD}
    if node.op in unary:
        if len(inputs) != 1:
            raise ValueError(f"{node.op.value} expects one input")
        if node.op is AlgebraOp.SOFTMAX and not -inputs[0].rank <= node.axis < inputs[0].rank:
            raise ValueError("SOFTMAX axis is outside its tensor rank")
        return inputs[0]
    if node.op is AlgebraOp.PROJECT:
        if len(inputs) != 1 or node.output_dimension is None:
            raise ValueError("PROJECT expects one input and output_dimension")
        return TensorSignature(inputs[0].rank, node.output_dimension)
    if node.op in binary:
        if len(inputs) != 2 or inputs[0] != inputs[1]:
            raise ValueError(f"{node.op.value} expects two identical tensor signatures")
        return inputs[0]
    raise AssertionError(f"unhandled algebra op {node.op.value}")


def _default_coords(
    batch: int, tokens: int, layout: PrimitiveLayout, like: Tensor
) -> Tensor:
    if layout is PrimitiveLayout.GRID and tokens == 8:
        y = torch.arange(2, device=like.device, dtype=like.dtype).repeat_interleave(4)
        x = torch.arange(4, device=like.device, dtype=like.dtype).repeat(2)
        coordinates = torch.stack((x / 3.0, y), dim=-1)
    else:
        x = torch.linspace(0.0, 1.0, tokens, device=like.device, dtype=like.dtype)
        coordinates = torch.stack((x, torch.zeros_like(x)), dim=-1)
    return coordinates.unsqueeze(0).expand(batch, -1, -1).contiguous()


def _require_equal_runtime_shapes(
    node: AlgebraNode, arguments: tuple[Tensor, ...]
) -> None:
    if arguments[0].shape != arguments[1].shape:
        raise ValueError(f"runtime shapes for {node.op.value} must be identical")


def _require_shape(tensor: Tensor, shape: tuple[int, ...], name: str) -> None:
    if tuple(tensor.shape) != shape:
        raise ValueError(f"{name} must have shape {shape}")


def _validate_enum_codes(tensor: Tensor, enum_type: type[IntEnum], name: str) -> None:
    allowed = {int(item) for item in enum_type}
    if bool(((tensor < min(allowed)) | (tensor > max(allowed))).any()):
        raise ValueError(f"{name} contains unknown codes")


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be an object")
    return cast(dict[str, object], value)


def _list(value: object, name: str) -> list[object]:
    if not isinstance(value, list):
        raise TypeError(f"{name} must be a list")
    return cast(list[object], value)


def _string(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    return value


def _string_tuple(value: object, name: str) -> tuple[str, ...]:
    raw = _list(value, name)
    if not all(isinstance(item, str) for item in raw):
        raise TypeError(f"{name} must contain strings")
    return tuple(cast(list[str], raw))


def _int(value: object, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    return value


def _optional_int(value: object, name: str) -> int | None:
    if value is None:
        return None
    return _int(value, name)


def _float(value: object, name: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be boolean")
    return value
