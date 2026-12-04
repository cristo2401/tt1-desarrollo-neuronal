"""Versioned, immutable and strictly serializable GALAXY physical IR."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final, TypeAlias, cast

PROGRAM_SCHEMA: Final = "phase5-galaxy1-r2-program-v2"
TENSOR_SCHEMA: Final = "phase5-galaxy1-r2-tensor-type-v1"
MODEL_DIMENSION: Final = 48
TOKEN_COUNT: Final = 8
BATCH_SYMBOL: Final = "B"
_NAME_PATTERN: Final = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,95}$")

Dimension: TypeAlias = int | str
AttrScalar: TypeAlias = str | int | float | bool
AttrValue: TypeAlias = AttrScalar | tuple[int | str, ...]
JsonValue: TypeAlias = None | bool | int | float | str | list["JsonValue"] | dict[str, "JsonValue"]


class DType(StrEnum):
    BOOL = "bool"
    FLOAT32 = "float32"
    FLOAT64 = "float64"

    @property
    def bytes(self) -> int:
        return {DType.BOOL: 1, DType.FLOAT32: 4, DType.FLOAT64: 8}[self]


class Axis(StrEnum):
    BATCH = "BATCH"
    TOKEN = "TOKEN"
    CHANNEL = "CHANNEL"
    FEATURE = "FEATURE"
    HEAD = "HEAD"
    QUERY = "QUERY"
    KEY = "KEY"
    GRID_Y = "GRID_Y"
    GRID_X = "GRID_X"
    STATE = "STATE"
    WINDOW = "WINDOW"


class Layout(StrEnum):
    SET = "SET"
    SEQUENCE = "SEQUENCE"
    GRID = "GRID"


class InitKind(StrEnum):
    ZERO = "ZERO"
    ONE = "ONE"
    IDENTITY = "IDENTITY"
    XAVIER_UNIFORM = "XAVIER_UNIFORM"


class Op(StrEnum):
    """Fundamental operations only; final human mechanisms are deliberately absent."""

    INPUT = "INPUT"
    PARAMETER = "PARAMETER"
    CONSTANT = "CONSTANT"
    IDENTITY = "IDENTITY"
    ADD = "ADD"
    SUBTRACT = "SUBTRACT"
    MULTIPLY = "MULTIPLY"
    DIVIDE_SAFE = "DIVIDE_SAFE"
    MATMUL = "MATMUL"
    REDUCE_SUM = "REDUCE_SUM"
    REDUCE_MEAN = "REDUCE_MEAN"
    REDUCE_MAX = "REDUCE_MAX"
    EXP = "EXP"
    LOG_SAFE = "LOG_SAFE"
    SIGMOID = "SIGMOID"
    TANH = "TANH"
    GELU = "GELU"
    RELU = "RELU"
    RESHAPE = "RESHAPE"
    PERMUTE = "PERMUTE"
    UNSQUEEZE = "UNSQUEEZE"
    SQUEEZE = "SQUEEZE"
    CONCAT = "CONCAT"
    SLICE = "SLICE"
    PAD = "PAD"
    BROADCAST_TO = "BROADCAST_TO"
    LAYOUT_CAST = "LAYOUT_CAST"
    SHIFT = "SHIFT"
    SELECT = "SELECT"
    STATE_READ = "STATE_READ"
    STATE_WRITE = "STATE_WRITE"
    CALL = "CALL"


@dataclass(frozen=True, slots=True)
class TensorType:
    dtype: DType
    shape: tuple[Dimension, ...]
    axes: tuple[Axis, ...]
    layout: Layout | None = None
    causal: bool = False
    masked: bool = False
    schema: str = TENSOR_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != TENSOR_SCHEMA:
            raise ValueError(f"unsupported tensor type schema: {self.schema}")
        if len(self.shape) != len(self.axes):
            raise ValueError("tensor shape and axes must have equal rank")
        if len(set(self.axes)) != len(self.axes):
            raise ValueError("tensor axes must be semantically unique")
        for index, dimension in enumerate(self.shape):
            if isinstance(dimension, bool):
                raise TypeError("boolean tensor dimensions are prohibited")
            if isinstance(dimension, int):
                if dimension < 1:
                    raise ValueError("concrete tensor dimensions must be positive")
            elif dimension != BATCH_SYMBOL:
                raise ValueError(f"unsupported symbolic dimension: {dimension!r}")
            if dimension == BATCH_SYMBOL and self.axes[index] is not Axis.BATCH:
                raise ValueError("the B symbol must annotate the BATCH axis")
        if Axis.BATCH in self.axes:
            batch_index = self.axes.index(Axis.BATCH)
            if batch_index != 0 or self.shape[batch_index] != BATCH_SYMBOL:
                raise ValueError("BATCH must be the leading symbolic B dimension")
        if self.layout is not None and Axis.TOKEN not in self.axes:
            raise ValueError("a tensor layout requires a TOKEN axis")
        if self.causal and self.layout is not Layout.SEQUENCE:
            raise ValueError("only SEQUENCE tensors may carry a causal contract")

    @property
    def rank(self) -> int:
        return len(self.shape)

    def element_count(self, *, batch_size: int = 1) -> int:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        product = 1
        for dimension in self.shape:
            product *= batch_size if dimension == BATCH_SYMBOL else cast(int, dimension)
        return product

    def byte_count(self, *, batch_size: int = 1) -> int:
        return self.element_count(batch_size=batch_size) * self.dtype.bytes

    def to_dict(self) -> dict[str, JsonValue]:
        return {
            "schema": self.schema,
            "dtype": self.dtype.value,
            "shape": list(self.shape),
            "axes": [axis.value for axis in self.axes],
            "layout": None if self.layout is None else self.layout.value,
            "causal": self.causal,
            "masked": self.masked,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> TensorType:
        _exact_keys(
            payload,
            {"schema", "dtype", "shape", "axes", "layout", "causal", "masked"},
            "tensor type",
        )
        raw_shape = _list(payload["shape"], "tensor shape")
        shape: list[Dimension] = []
        for value in raw_shape:
            if isinstance(value, bool) or not isinstance(value, (int, str)):
                raise TypeError("tensor dimensions must be integers or B")
            shape.append(value)
        raw_axes = _string_list(payload["axes"], "tensor axes")
        raw_layout = payload["layout"]
        return cls(
            schema=_string(payload["schema"], "tensor schema"),
            dtype=DType(_string(payload["dtype"], "tensor dtype")),
            shape=tuple(shape),
            axes=tuple(Axis(value) for value in raw_axes),
            layout=None if raw_layout is None else Layout(_string(raw_layout, "tensor layout")),
            causal=_boolean(payload["causal"], "tensor causal"),
            masked=_boolean(payload["masked"], "tensor masked"),
        )


@dataclass(frozen=True, slots=True)
class ParameterSpec:
    name: str
    tensor_type: TensorType
    init: InitKind = InitKind.XAVIER_UNIFORM
    trainable: bool = True

    def __post_init__(self) -> None:
        _validate_name(self.name, "parameter")
        if Axis.BATCH in self.tensor_type.axes:
            raise ValueError("parameters cannot carry a BATCH axis")
        if self.tensor_type.dtype is DType.BOOL:
            raise ValueError("boolean parameters are prohibited")
        if self.init is InitKind.IDENTITY and (
            self.tensor_type.rank != 2 or self.tensor_type.shape[0] != self.tensor_type.shape[1]
        ):
            raise ValueError("IDENTITY initialization requires a square rank-2 parameter")

    def to_dict(self) -> dict[str, JsonValue]:
        return {
            "name": self.name,
            "tensor_type": self.tensor_type.to_dict(),
            "init": self.init.value,
            "trainable": self.trainable,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> ParameterSpec:
        _exact_keys(payload, {"name", "tensor_type", "init", "trainable"}, "parameter")
        return cls(
            name=_string(payload["name"], "parameter name"),
            tensor_type=TensorType.from_dict(_mapping(payload["tensor_type"], "parameter type")),
            init=InitKind(_string(payload["init"], "parameter init")),
            trainable=_boolean(payload["trainable"], "parameter trainable"),
        )


@dataclass(frozen=True, slots=True)
class StateSlotSpec:
    name: str
    tensor_type: TensorType
    init: InitKind = InitKind.ZERO

    def __post_init__(self) -> None:
        _validate_name(self.name, "state slot")
        if self.tensor_type.dtype is DType.BOOL:
            raise ValueError("boolean state slots are not supported in R2")
        if self.init not in {InitKind.ZERO, InitKind.ONE}:
            raise ValueError("state slots support only ZERO or ONE initialization")

    def to_dict(self) -> dict[str, JsonValue]:
        return {
            "name": self.name,
            "tensor_type": self.tensor_type.to_dict(),
            "init": self.init.value,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> StateSlotSpec:
        _exact_keys(payload, {"name", "tensor_type", "init"}, "state slot")
        return cls(
            name=_string(payload["name"], "state name"),
            tensor_type=TensorType.from_dict(_mapping(payload["tensor_type"], "state type")),
            init=InitKind(_string(payload["init"], "state init")),
        )


@dataclass(frozen=True, slots=True)
class Node:
    name: str
    op: Op
    inputs: tuple[str, ...] = ()
    attrs: tuple[tuple[str, AttrValue], ...] = ()

    def __post_init__(self) -> None:
        _validate_name(self.name, "node")
        for input_name in self.inputs:
            _validate_name(input_name, "node input")
        keys = tuple(key for key, _ in self.attrs)
        if keys != tuple(sorted(keys)) or len(keys) != len(set(keys)):
            raise ValueError("node attributes must be unique and sorted")
        for key, value in self.attrs:
            _validate_name(key, "attribute")
            _validate_attr_value(value)

    def attr(self, name: str, default: AttrValue | None = None) -> AttrValue | None:
        return dict(self.attrs).get(name, default)

    def to_dict(self) -> dict[str, JsonValue]:
        return {
            "name": self.name,
            "op": self.op.value,
            "inputs": list(self.inputs),
            "attrs": {key: _attr_to_json(value) for key, value in self.attrs},
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> Node:
        _exact_keys(payload, {"name", "op", "inputs", "attrs"}, "node")
        raw_attrs = _mapping(payload["attrs"], "node attrs")
        attrs: list[tuple[str, AttrValue]] = []
        for key, value in sorted(raw_attrs.items()):
            attrs.append((key, _attr_from_json(value)))
        return cls(
            name=_string(payload["name"], "node name"),
            op=Op(_string(payload["op"], "node op")),
            inputs=tuple(_string_list(payload["inputs"], "node inputs")),
            attrs=tuple(attrs),
        )


@dataclass(frozen=True, slots=True)
class Program:
    name: str
    layout: Layout
    input_type: TensorType
    nodes: tuple[Node, ...]
    output: str
    parameters: tuple[ParameterSpec, ...] = ()
    states: tuple[StateSlotSpec, ...] = ()
    schema: str = PROGRAM_SCHEMA

    def __post_init__(self) -> None:
        _validate_name(self.name, "program")
        _validate_name(self.output, "program output")
        if self.schema != PROGRAM_SCHEMA:
            raise ValueError(f"unsupported program schema: {self.schema}")
        if self.input_type.layout is not self.layout:
            raise ValueError("program layout must equal the external input layout")
        parameter_names = tuple(item.name for item in self.parameters)
        state_names = tuple(item.name for item in self.states)
        if len(parameter_names) != len(set(parameter_names)):
            raise ValueError("parameter names must be unique")
        if len(state_names) != len(set(state_names)):
            raise ValueError("state slot names must be unique")
        if set(parameter_names) & set(state_names):
            raise ValueError("parameters and state slots require disjoint namespaces")

    def to_dict(self, *, include_name: bool = True) -> dict[str, JsonValue]:
        payload: dict[str, JsonValue] = {
            "schema": self.schema,
            "layout": self.layout.value,
            "input_type": self.input_type.to_dict(),
            "nodes": [node.to_dict() for node in self.nodes],
            "output": self.output,
            "parameters": [item.to_dict() for item in self.parameters],
            "states": [item.to_dict() for item in self.states],
        }
        if include_name:
            payload["name"] = self.name
        return payload

    def source_json(self) -> str:
        return canonical_json(self.to_dict())

    def source_sha256(self) -> str:
        return sha256_json(self.to_dict())

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> Program:
        _exact_keys(
            payload,
            {
                "schema",
                "name",
                "layout",
                "input_type",
                "nodes",
                "output",
                "parameters",
                "states",
            },
            "program",
        )
        return cls(
            schema=_string(payload["schema"], "program schema"),
            name=_string(payload["name"], "program name"),
            layout=Layout(_string(payload["layout"], "program layout")),
            input_type=TensorType.from_dict(_mapping(payload["input_type"], "input type")),
            nodes=tuple(
                Node.from_dict(_mapping(item, "node"))
                for item in _list(payload["nodes"], "program nodes")
            ),
            output=_string(payload["output"], "program output"),
            parameters=tuple(
                ParameterSpec.from_dict(_mapping(item, "parameter"))
                for item in _list(payload["parameters"], "program parameters")
            ),
            states=tuple(
                StateSlotSpec.from_dict(_mapping(item, "state slot"))
                for item in _list(payload["states"], "program states")
            ),
        )

    @classmethod
    def from_json(cls, payload: str) -> Program:
        raw = json.loads(payload)
        return cls.from_dict(_mapping(raw, "program"))


def attrs(**values: AttrValue) -> tuple[tuple[str, AttrValue], ...]:
    """Build sorted immutable node attributes without accepting nulls or nested objects."""

    return tuple(sorted(values.items()))


def canonical_json(value: Mapping[str, JsonValue]) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256_json(value: Mapping[str, JsonValue]) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _validate_name(value: str, label: str) -> None:
    if not _NAME_PATTERN.fullmatch(value):
        raise ValueError(f"invalid {label} name: {value!r}")


def _validate_attr_value(value: AttrValue) -> None:
    if isinstance(value, bool):
        return
    if isinstance(value, int):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("node attributes must be finite")
        return
    if isinstance(value, str):
        return
    if isinstance(value, tuple):
        if not value:
            return
        if all(
            (isinstance(item, int) and not isinstance(item, bool)) or isinstance(item, str)
            for item in value
        ):
            return
    raise TypeError(f"unsupported node attribute value: {value!r}")


def _attr_to_json(value: AttrValue) -> JsonValue:
    if isinstance(value, tuple):
        return list(value)
    return value


def _attr_from_json(value: object) -> AttrValue:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("node attribute floats must be finite")
        return value
    if isinstance(value, str):
        return value
    if isinstance(value, list) and all(
        (isinstance(item, int) and not isinstance(item, bool)) or isinstance(item, str)
        for item in value
    ):
        return tuple(cast(list[int | str], value))
    raise TypeError("node attributes must be scalar or homogeneous integer/string lists")


def _exact_keys(payload: Mapping[str, object], expected: set[str], label: str) -> None:
    if set(payload) != expected:
        raise ValueError(
            f"{label} keys mismatch: expected={sorted(expected)}, got={sorted(payload)}"
        )


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise TypeError(f"{label} must be an object with string keys")
    return cast(Mapping[str, object], value)


def _list(value: object, label: str) -> list[object]:
    if not isinstance(value, list):
        raise TypeError(f"{label} must be a list")
    return value


def _string(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a string")
    return value


def _string_list(value: object, label: str) -> Sequence[str]:
    items = _list(value, label)
    if not all(isinstance(item, str) for item in items):
        raise TypeError(f"{label} must contain only strings")
    return cast(list[str], items)


def _boolean(value: object, label: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{label} must be boolean")
    return value
