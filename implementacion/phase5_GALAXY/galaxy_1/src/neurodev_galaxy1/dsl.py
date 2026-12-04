"""Typed, bounded and canonical neural program intermediate representation."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Final, TypeAlias, cast

from neurodev_phase5sol.primitives import PrimitiveLayout

MODEL_DIMENSION: Final = 48
TOKEN_COUNT: Final = 8
PROGRAM_SCHEMA: Final = "phase5-galaxy1-program-v1"
CELL_SCHEMA: Final = "phase5-galaxy1-scan-cell-v1"
JsonScalar: TypeAlias = str | int | float | bool


class ValueKind(StrEnum):
    TOKENS = "TOKENS"
    EDGES = "EDGES"
    STATE = "STATE"


class GraphOp(StrEnum):
    INPUT = "INPUT"
    NORM = "NORM"
    PROJECT = "PROJECT"
    ADD = "ADD"
    MULTIPLY = "MULTIPLY"
    SIGMOID = "SIGMOID"
    TANH = "TANH"
    GELU = "GELU"
    ONE_MINUS = "ONE_MINUS"
    SHIFT = "SHIFT"
    QK_SCORE = "QK_SCORE"
    MASK = "MASK"
    SOFTMAX = "SOFTMAX"
    AGGREGATE = "AGGREGATE"
    POOL = "POOL"
    BROADCAST = "BROADCAST"
    SCAN = "SCAN"


class CellOp(StrEnum):
    INPUT_TOKEN = "INPUT_TOKEN"
    INPUT_STATE = "INPUT_STATE"
    PROJECT = "PROJECT"
    ADD = "ADD"
    MULTIPLY = "MULTIPLY"
    SIGMOID = "SIGMOID"
    TANH = "TANH"
    ONE_MINUS = "ONE_MINUS"


@dataclass(frozen=True, slots=True)
class GraphNode:
    name: str
    op: GraphOp
    inputs: tuple[str, ...] = ()
    attrs: tuple[tuple[str, JsonScalar], ...] = ()

    def __post_init__(self) -> None:
        _validate_name(self.name)
        if len(set(self.inputs)) != len(self.inputs):
            raise ValueError("node inputs must be unique")
        keys = tuple(key for key, _ in self.attrs)
        if keys != tuple(sorted(keys)) or len(set(keys)) != len(keys):
            raise ValueError("node attrs must be unique and sorted")

    def attr(self, name: str, default: JsonScalar | None = None) -> JsonScalar | None:
        return dict(self.attrs).get(name, default)

    def to_dict(self, *, canonical: bool = False) -> dict[str, object]:
        inputs = self.inputs
        if canonical and self.op in {GraphOp.ADD, GraphOp.MULTIPLY}:
            inputs = tuple(sorted(inputs))
        return {
            "name": self.name,
            "op": self.op.value,
            "inputs": list(inputs),
            "attrs": {key: value for key, value in self.attrs},
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> GraphNode:
        _exact_keys(payload, {"name", "op", "inputs", "attrs"}, "graph node")
        inputs = _string_list(payload["inputs"], "node inputs")
        attrs = _attrs(payload["attrs"])
        return cls(
            name=_string(payload["name"], "node name"),
            op=GraphOp(_string(payload["op"], "node op")),
            inputs=tuple(inputs),
            attrs=attrs,
        )


@dataclass(frozen=True, slots=True)
class CellNode:
    name: str
    op: CellOp
    inputs: tuple[str, ...] = ()
    attrs: tuple[tuple[str, JsonScalar], ...] = ()

    def __post_init__(self) -> None:
        _validate_name(self.name)
        keys = tuple(key for key, _ in self.attrs)
        if keys != tuple(sorted(keys)) or len(set(keys)) != len(keys):
            raise ValueError("cell attrs must be unique and sorted")

    def attr(self, name: str, default: JsonScalar | None = None) -> JsonScalar | None:
        return dict(self.attrs).get(name, default)

    def to_dict(self, *, canonical: bool = False) -> dict[str, object]:
        inputs = self.inputs
        if canonical and self.op in {CellOp.ADD, CellOp.MULTIPLY}:
            inputs = tuple(sorted(inputs))
        return {
            "name": self.name,
            "op": self.op.value,
            "inputs": list(inputs),
            "attrs": {key: value for key, value in self.attrs},
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> CellNode:
        _exact_keys(payload, {"name", "op", "inputs", "attrs"}, "cell node")
        return cls(
            name=_string(payload["name"], "cell node name"),
            op=CellOp(_string(payload["op"], "cell node op")),
            inputs=tuple(_string_list(payload["inputs"], "cell node inputs")),
            attrs=_attrs(payload["attrs"]),
        )


@dataclass(frozen=True, slots=True)
class ScanCellSpec:
    nodes: tuple[CellNode, ...]
    output: str
    schema: str = CELL_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != CELL_SCHEMA:
            raise ValueError(f"unsupported scan cell schema: {self.schema}")
        _validate_cell(self)

    def to_dict(self, *, canonical: bool = False) -> dict[str, object]:
        return {
            "schema": self.schema,
            "nodes": [node.to_dict(canonical=canonical) for node in self.nodes],
            "output": self.output,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> ScanCellSpec:
        _exact_keys(payload, {"schema", "nodes", "output"}, "scan cell")
        nodes = _object_list(payload["nodes"], "cell nodes")
        return cls(
            schema=_string(payload["schema"], "cell schema"),
            nodes=tuple(CellNode.from_dict(item) for item in nodes),
            output=_string(payload["output"], "cell output"),
        )


@dataclass(frozen=True, slots=True)
class ProgramBudget:
    maximum_nodes: int = 40
    maximum_depth: int = 24
    maximum_parameters: int = 30_000
    maximum_attention_edges: int = 4 * TOKEN_COUNT * TOKEN_COUNT

    def __post_init__(self) -> None:
        if min(
            self.maximum_nodes,
            self.maximum_depth,
            self.maximum_parameters,
            self.maximum_attention_edges,
        ) < 1:
            raise ValueError("all program budgets must be positive")

    def to_dict(self) -> dict[str, int]:
        return {
            "maximum_nodes": self.maximum_nodes,
            "maximum_depth": self.maximum_depth,
            "maximum_parameters": self.maximum_parameters,
            "maximum_attention_edges": self.maximum_attention_edges,
        }


@dataclass(frozen=True, slots=True)
class ProgramAudit:
    node_count: int
    cell_node_count: int
    depth: int
    parameter_count: int
    attention_edges: int
    output_kind: ValueKind
    output_width: int
    program_sha256: str

    def to_dict(self) -> dict[str, object]:
        return {
            "node_count": self.node_count,
            "cell_node_count": self.cell_node_count,
            "depth": self.depth,
            "parameter_count": self.parameter_count,
            "attention_edges": self.attention_edges,
            "output_kind": self.output_kind.value,
            "output_width": self.output_width,
            "program_sha256": self.program_sha256,
        }


@dataclass(frozen=True, slots=True)
class ProgramSpec:
    name: str
    layout: PrimitiveLayout
    nodes: tuple[GraphNode, ...]
    output: str
    cell: ScanCellSpec | None = None
    schema: str = PROGRAM_SCHEMA

    def __post_init__(self) -> None:
        _validate_name(self.name)
        if self.schema != PROGRAM_SCHEMA:
            raise ValueError(f"unsupported program schema: {self.schema}")

    def validate(self, budget: ProgramBudget | None = None) -> ProgramAudit:
        return validate_program(self, ProgramBudget() if budget is None else budget)

    def to_dict(self, *, canonical: bool = False) -> dict[str, object]:
        return {
            "schema": self.schema,
            "name": self.name,
            "layout": self.layout.name,
            "nodes": [node.to_dict(canonical=canonical) for node in self.nodes],
            "output": self.output,
            "cell": self.cell.to_dict(canonical=canonical) if self.cell is not None else None,
        }

    def canonical_json(self) -> str:
        payload = self.to_dict(canonical=True)
        payload.pop("name")
        return json.dumps(
            payload, sort_keys=True, separators=(",", ":"), allow_nan=False
        )

    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> ProgramSpec:
        _exact_keys(payload, {"schema", "name", "layout", "nodes", "output", "cell"}, "program")
        nodes = _object_list(payload["nodes"], "program nodes")
        raw_cell = payload["cell"]
        return cls(
            schema=_string(payload["schema"], "program schema"),
            name=_string(payload["name"], "program name"),
            layout=PrimitiveLayout[_string(payload["layout"], "program layout")],
            nodes=tuple(GraphNode.from_dict(item) for item in nodes),
            output=_string(payload["output"], "program output"),
            cell=None if raw_cell is None else ScanCellSpec.from_dict(_object(raw_cell, "cell")),
        )

    @classmethod
    def from_json(cls, payload: str) -> ProgramSpec:
        raw = json.loads(payload)
        return cls.from_dict(_object(raw, "program"))


@dataclass(frozen=True, slots=True)
class _Signature:
    kind: ValueKind
    width: int
    heads: int = 0


def validate_program(program: ProgramSpec, budget: ProgramBudget) -> ProgramAudit:
    if not program.nodes:
        raise ValueError("a program must contain nodes")
    if len(program.nodes) > budget.maximum_nodes:
        raise ValueError("program exceeds node budget")
    names: set[str] = set()
    signatures: dict[str, _Signature] = {}
    depths: dict[str, int] = {}
    parameters = 0
    attention_edges = 0
    for index, node in enumerate(program.nodes):
        if node.name in names:
            raise ValueError(f"duplicate graph node: {node.name}")
        missing = [name for name in node.inputs if name not in signatures]
        if missing:
            raise ValueError(f"node {node.name} has forward or missing inputs: {missing}")
        signature, node_parameters, edges = _infer_graph_node(program, node, signatures, index)
        signatures[node.name] = signature
        parameters += node_parameters
        attention_edges += edges
        depths[node.name] = 1 + max((depths[name] for name in node.inputs), default=0)
        names.add(node.name)
    if program.output not in signatures:
        raise ValueError("program output does not exist")
    output = signatures[program.output]
    if output != _Signature(ValueKind.TOKENS, MODEL_DIMENSION):
        raise ValueError("program output must be TOKENS with width 48")
    scan_count = sum(node.op is GraphOp.SCAN for node in program.nodes)
    if scan_count and program.cell is None:
        raise ValueError("SCAN requires a typed cell")
    if not scan_count and program.cell is not None:
        raise ValueError("orphan scan cell is prohibited")
    cell_nodes = 0
    if program.cell is not None:
        cell_parameters, cell_depth = _validate_cell(program.cell)
        parameters += cell_parameters
        cell_nodes = len(program.cell.nodes)
        depths[program.output] = max(depths[program.output], cell_depth + 1)
    depth = max(depths.values())
    if depth > budget.maximum_depth:
        raise ValueError("program exceeds depth budget")
    if parameters > budget.maximum_parameters:
        raise ValueError("program exceeds parameter budget")
    if attention_edges > budget.maximum_attention_edges:
        raise ValueError("program exceeds attention edge budget")
    return ProgramAudit(
        node_count=len(program.nodes),
        cell_node_count=cell_nodes,
        depth=depth,
        parameter_count=parameters,
        attention_edges=attention_edges,
        output_kind=output.kind,
        output_width=output.width,
        program_sha256=program.sha256(),
    )


def _infer_graph_node(
    program: ProgramSpec,
    node: GraphNode,
    values: Mapping[str, _Signature],
    index: int,
) -> tuple[_Signature, int, int]:
    inputs = tuple(values[name] for name in node.inputs)
    if node.op is GraphOp.INPUT:
        if index != 0 or node.inputs or node.attrs:
            raise ValueError("INPUT must be the first parameter-free node")
        return _Signature(ValueKind.TOKENS, MODEL_DIMENSION), 0, 0
    if node.op is GraphOp.NORM:
        _arity(node, inputs, 1)
        _require_vector(inputs[0], node.name)
        return inputs[0], 2 * inputs[0].width, 0
    if node.op is GraphOp.PROJECT:
        _arity(node, inputs, 1)
        _require_vector(inputs[0], node.name)
        out_width = _positive_int(node.attr("out_width"), "out_width")
        bias = _boolean(node.attr("bias", True), "bias")
        parameters = inputs[0].width * out_width + (out_width if bias else 0)
        return _Signature(inputs[0].kind, out_width), parameters, 0
    if node.op in {GraphOp.SIGMOID, GraphOp.TANH, GraphOp.GELU, GraphOp.ONE_MINUS}:
        _arity(node, inputs, 1)
        _require_vector(inputs[0], node.name)
        return inputs[0], 0, 0
    if node.op in {GraphOp.ADD, GraphOp.MULTIPLY}:
        _arity(node, inputs, 2)
        if inputs[0] != inputs[1] or inputs[0].kind is ValueKind.EDGES:
            raise ValueError(f"{node.name} requires identical vector signatures")
        return inputs[0], 0, 0
    if node.op is GraphOp.SHIFT:
        _arity(node, inputs, 1)
        if inputs[0].kind is not ValueKind.TOKENS:
            raise ValueError("SHIFT requires TOKENS")
        _validate_shift(program.layout, node)
        return inputs[0], 0, 0
    if node.op is GraphOp.QK_SCORE:
        _arity(node, inputs, 2)
        if inputs[0] != inputs[1] or inputs[0].kind is not ValueKind.TOKENS:
            raise ValueError("QK_SCORE requires equal token widths")
        heads = _positive_int(node.attr("heads"), "heads")
        if inputs[0].width % heads:
            raise ValueError("attention heads must divide token width")
        return _Signature(ValueKind.EDGES, TOKEN_COUNT, heads), 0, heads * TOKEN_COUNT**2
    if node.op is GraphOp.MASK:
        _arity(node, inputs, 1)
        if inputs[0].kind is not ValueKind.EDGES:
            raise ValueError("MASK requires EDGES")
        mode = _string(node.attr("mode"), "mask mode")
        expected = "CAUSAL" if program.layout is PrimitiveLayout.SEQUENCE else "FULL"
        if mode != expected:
            raise ValueError(f"{program.layout.name} requires {expected} attention mask")
        return inputs[0], 0, 0
    if node.op is GraphOp.SOFTMAX:
        _arity(node, inputs, 1)
        if inputs[0].kind is not ValueKind.EDGES:
            raise ValueError("SOFTMAX requires EDGES")
        producer = next(item for item in program.nodes if item.name == node.inputs[0])
        if producer.op is not GraphOp.MASK:
            raise ValueError("attention SOFTMAX must consume an explicit MASK")
        return inputs[0], 0, 0
    if node.op is GraphOp.AGGREGATE:
        _arity(node, inputs, 2)
        edges, tokens = inputs
        if edges.kind is not ValueKind.EDGES or tokens.kind is not ValueKind.TOKENS:
            raise ValueError("AGGREGATE requires EDGES and TOKENS")
        if tokens.width % edges.heads:
            raise ValueError("value width must be divisible by edge heads")
        return tokens, 0, 0
    if node.op is GraphOp.POOL:
        _arity(node, inputs, 1)
        if inputs[0].kind is not ValueKind.TOKENS:
            raise ValueError("POOL requires TOKENS")
        return _Signature(ValueKind.STATE, inputs[0].width), 0, 0
    if node.op is GraphOp.BROADCAST:
        _arity(node, inputs, 1)
        if inputs[0].kind is not ValueKind.STATE:
            raise ValueError("BROADCAST requires STATE")
        return _Signature(ValueKind.TOKENS, inputs[0].width), 0, 0
    if node.op is GraphOp.SCAN:
        _arity(node, inputs, 1)
        if program.layout is not PrimitiveLayout.SEQUENCE:
            raise ValueError("SCAN is restricted to SEQUENCE")
        if inputs[0] != _Signature(ValueKind.TOKENS, MODEL_DIMENSION):
            raise ValueError("SCAN requires TOKENS width 48")
        return inputs[0], 0, 0
    raise AssertionError(node.op)


def _validate_cell(cell: ScanCellSpec) -> tuple[int, int]:
    if not cell.nodes:
        raise ValueError("scan cell cannot be empty")
    values: dict[str, _Signature] = {}
    depths: dict[str, int] = {}
    parameters = 0
    for index, node in enumerate(cell.nodes):
        if node.name in values:
            raise ValueError(f"duplicate cell node: {node.name}")
        if any(name not in values for name in node.inputs):
            raise ValueError(f"cell node {node.name} has forward or missing input")
        inputs = tuple(values[name] for name in node.inputs)
        if node.op in {CellOp.INPUT_TOKEN, CellOp.INPUT_STATE}:
            expected_index = 0 if node.op is CellOp.INPUT_TOKEN else 1
            if index != expected_index or node.inputs or node.attrs:
                raise ValueError("cell inputs must be token then state")
            signature = _Signature(ValueKind.STATE, MODEL_DIMENSION)
        elif node.op is CellOp.PROJECT:
            _arity_cell(node, inputs, 1)
            out_width = _positive_int(node.attr("out_width"), "cell out_width")
            bias = _boolean(node.attr("bias", True), "cell bias")
            signature = _Signature(ValueKind.STATE, out_width)
            parameters += inputs[0].width * out_width + (out_width if bias else 0)
        elif node.op in {CellOp.ADD, CellOp.MULTIPLY}:
            _arity_cell(node, inputs, 2)
            if inputs[0] != inputs[1]:
                raise ValueError("cell binary ops require equal widths")
            signature = inputs[0]
        elif node.op in {CellOp.SIGMOID, CellOp.TANH, CellOp.ONE_MINUS}:
            _arity_cell(node, inputs, 1)
            signature = inputs[0]
        else:  # pragma: no cover
            raise AssertionError(node.op)
        values[node.name] = signature
        depths[node.name] = 1 + max((depths[name] for name in node.inputs), default=0)
    if cell.output not in values or values[cell.output] != _Signature(ValueKind.STATE, 48):
        raise ValueError("scan cell output must be STATE width 48")
    return parameters, max(depths.values())


def attrs(**values: JsonScalar) -> tuple[tuple[str, JsonScalar], ...]:
    return tuple(sorted(values.items()))


def _validate_shift(layout: PrimitiveLayout, node: GraphNode) -> None:
    dt = _integer(node.attr("dt", 0), "dt")
    dx = _integer(node.attr("dx", 0), "dx")
    dy = _integer(node.attr("dy", 0), "dy")
    if layout is PrimitiveLayout.SEQUENCE:
        if dx or dy or dt not in {-2, -1, 0}:
            raise ValueError("SEQUENCE SHIFT must be causal with dt in {-2,-1,0}")
    elif layout is PrimitiveLayout.GRID:
        if dt or dx not in {-1, 0, 1} or dy not in {-1, 0, 1}:
            raise ValueError("GRID SHIFT requires dx/dy in {-1,0,1}")
    elif dt or dx or dy:
        raise ValueError("SET has no shift topology")


def _arity(node: GraphNode, inputs: tuple[_Signature, ...], expected: int) -> None:
    if len(inputs) != expected:
        raise ValueError(f"{node.name} expects {expected} inputs")


def _arity_cell(node: CellNode, inputs: tuple[_Signature, ...], expected: int) -> None:
    if len(inputs) != expected:
        raise ValueError(f"cell {node.name} expects {expected} inputs")


def _require_vector(signature: _Signature, name: str) -> None:
    if signature.kind is ValueKind.EDGES:
        raise ValueError(f"{name} requires TOKENS or STATE")


def _validate_name(value: str) -> None:
    if not value or not value.replace("_", "a").isalnum() or not value[0].isalpha():
        raise ValueError(f"invalid program identifier: {value!r}")


def _exact_keys(payload: Mapping[str, object], expected: set[str], name: str) -> None:
    if set(payload) != expected:
        raise ValueError(f"{name} keys mismatch")


def _object(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be an object")
    return cast(dict[str, object], value)


def _object_list(value: object, name: str) -> list[Mapping[str, object]]:
    if not isinstance(value, list):
        raise TypeError(f"{name} must be a list")
    return [_object(item, name) for item in value]


def _string_list(value: object, name: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise TypeError(f"{name} must be a list of strings")
    return cast(list[str], value)


def _attrs(value: object) -> tuple[tuple[str, JsonScalar], ...]:
    mapping = _object(value, "attrs")
    result: list[tuple[str, JsonScalar]] = []
    for key, item in mapping.items():
        if not isinstance(item, (str, int, float, bool)):
            raise TypeError("attribute values must be JSON scalars")
        result.append((key, item))
    return tuple(sorted(result))


def _string(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    return value


def _positive_int(value: object, name: str) -> int:
    result = _integer(value, name)
    if result < 1:
        raise ValueError(f"{name} must be positive")
    return result


def _integer(value: object, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    return value


def _boolean(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a boolean")
    return value
