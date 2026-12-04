"""Fail-closed type/effect verification and static resource accounting."""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, cast

from .canonical import CanonicalProgram, canonicalize_program
from .ir import (
    BATCH_SYMBOL,
    MODEL_DIMENSION,
    TOKEN_COUNT,
    Axis,
    DType,
    JsonValue,
    Layout,
    Node,
    Op,
    ParameterSpec,
    Program,
    StateSlotSpec,
    TensorType,
    canonical_json,
)
from .macros import ExpansionAudit, MacroRegistry, expand_macros

VERIFICATION_SCHEMA: Final = "phase5-galaxy1-r2-verification-v2"
_UNARY_FLOAT_OPS: Final = {
    Op.EXP,
    Op.LOG_SAFE,
    Op.SIGMOID,
    Op.TANH,
    Op.GELU,
    Op.RELU,
}
_BINARY_FLOAT_OPS: Final = {Op.ADD, Op.SUBTRACT, Op.MULTIPLY, Op.DIVIDE_SAFE}


@dataclass(frozen=True, slots=True)
class ProgramBudget:
    maximum_nodes: int = 64
    maximum_depth: int = 32
    maximum_parameters: int = 2_500_000
    maximum_parameter_bytes: int = 20_000_000
    maximum_state_bytes_per_example: int = 1_000_000
    maximum_forward_macs_per_example: int = 25_000_000
    maximum_activation_bytes_per_example: int = 16_000_000

    def __post_init__(self) -> None:
        if min(self.to_dict().values()) < 1:
            raise ValueError("all program budgets must be positive")

    def to_dict(self) -> dict[str, int]:
        return {
            "maximum_nodes": self.maximum_nodes,
            "maximum_depth": self.maximum_depth,
            "maximum_parameters": self.maximum_parameters,
            "maximum_parameter_bytes": self.maximum_parameter_bytes,
            "maximum_state_bytes_per_example": self.maximum_state_bytes_per_example,
            "maximum_forward_macs_per_example": self.maximum_forward_macs_per_example,
            "maximum_activation_bytes_per_example": self.maximum_activation_bytes_per_example,
        }


@dataclass(frozen=True, slots=True)
class EffectSignature:
    state_reads: tuple[str, ...] = ()
    state_writes: tuple[str, ...] = ()

    @property
    def pure(self) -> bool:
        return not self.state_reads and not self.state_writes

    def to_dict(self) -> dict[str, JsonValue]:
        return {"state_reads": list(self.state_reads), "state_writes": list(self.state_writes)}


@dataclass(frozen=True, slots=True)
class CostReport:
    node_count: int
    depth: int
    resident_parameters: int
    trainable_parameters: int
    parameter_bytes: int
    persistent_state_bytes_per_example: int
    peak_activation_bytes_per_example: int
    forward_macs_per_example: int
    forward_non_mac_flops_per_example: int
    convention: str = "ONE_MULTIPLY_ACCUMULATE_EQUALS_ONE_MAC_DENSE_MASKING"

    def to_dict(self) -> dict[str, JsonValue]:
        return {
            "node_count": self.node_count,
            "depth": self.depth,
            "resident_parameters": self.resident_parameters,
            "trainable_parameters": self.trainable_parameters,
            "parameter_bytes": self.parameter_bytes,
            "persistent_state_bytes_per_example": self.persistent_state_bytes_per_example,
            "peak_activation_bytes_per_example": self.peak_activation_bytes_per_example,
            "forward_macs_per_example": self.forward_macs_per_example,
            "forward_non_mac_flops_per_example": self.forward_non_mac_flops_per_example,
            "convention": self.convention,
        }


@dataclass(frozen=True, slots=True)
class VerifiedProgram:
    source_program: Program
    physical_program: Program
    canonical: CanonicalProgram
    expansion: ExpansionAudit
    node_types: tuple[tuple[str, TensorType], ...]
    node_effects: tuple[tuple[str, EffectSignature], ...]
    cost: CostReport
    budget: ProgramBudget
    verification_policy_sha256: str
    schema: str = VERIFICATION_SCHEMA

    @property
    def program_sha256(self) -> str:
        return self.canonical.structural_sha256

    @property
    def output_type(self) -> TensorType:
        return dict(self.node_types)[self.physical_program.output]

    def type_of(self, node_name: str) -> TensorType:
        try:
            return dict(self.node_types)[node_name]
        except KeyError as error:
            raise KeyError(f"verified program has no node {node_name!r}") from error

    def to_dict(self) -> dict[str, JsonValue]:
        return {
            "schema": self.schema,
            "source_program_sha256": self.source_program.source_sha256(),
            "physical_program_sha256": self.physical_program.source_sha256(),
            "canonical_program_sha256": self.program_sha256,
            "normalization_certificate_sha256": self.canonical.normalization.sha256(),
            "expansion": {
                "source_program_sha256": self.expansion.source_program_sha256,
                "registry_sha256": self.expansion.registry_sha256,
                "expanded_program_sha256": self.expansion.expanded_program_sha256,
                "calls_expanded": self.expansion.calls_expanded,
                "physical_node_count": self.expansion.physical_node_count,
            },
            "node_types": {name: item.to_dict() for name, item in self.node_types},
            "node_effects": {name: item.to_dict() for name, item in self.node_effects},
            "cost": self.cost.to_dict(),
            "budget": cast(dict[str, JsonValue], self.budget.to_dict()),
            "verification_policy_sha256": self.verification_policy_sha256,
        }


@dataclass(frozen=True, slots=True)
class _Inference:
    node_types: dict[str, TensorType]
    node_effects: dict[str, EffectSignature]
    depths: dict[str, int]
    cost: CostReport


def verify_program(
    program: Program,
    *,
    registry: MacroRegistry | None = None,
    budget: ProgramBudget | None = None,
) -> VerifiedProgram:
    """Expand, typecheck, canonicalize, recheck and budget a source program."""

    resolved_registry = MacroRegistry() if registry is None else registry
    resolved_budget = ProgramBudget() if budget is None else budget
    _validate_external_abi(program)
    physical, expansion = expand_macros(program, resolved_registry)
    if any(node.op is Op.CALL for node in physical.nodes):
        raise ValueError("macro expansion left a CALL in the physical program")
    _infer_program(physical, resolved_budget, enforce_budget=False)
    canonical = canonicalize_program(physical)
    inference = _infer_program(canonical.program, resolved_budget, enforce_budget=True)
    policy_payload: dict[str, JsonValue] = {
        "schema": VERIFICATION_SCHEMA,
        "budget": cast(dict[str, JsonValue], resolved_budget.to_dict()),
        "external_abi": [BATCH_SYMBOL, TOKEN_COUNT, MODEL_DIMENSION],
        "implicit_broadcasting": False,
        "rng_in_program": False,
        "state_writes_are_staged": True,
        "exact_rewrite_semantics": canonical.normalization.semantics,
    }
    policy_hash = hashlib.sha256(canonical_json(policy_payload).encode("utf-8")).hexdigest()
    node_order = tuple(node.name for node in canonical.program.nodes)
    return VerifiedProgram(
        source_program=program,
        physical_program=canonical.program,
        canonical=canonical,
        expansion=expansion,
        node_types=tuple((name, inference.node_types[name]) for name in node_order),
        node_effects=tuple((name, inference.node_effects[name]) for name in node_order),
        cost=inference.cost,
        budget=resolved_budget,
        verification_policy_sha256=policy_hash,
    )


def _validate_external_abi(program: Program) -> None:
    expected = TensorType(
        DType.FLOAT32,
        (BATCH_SYMBOL, TOKEN_COUNT, MODEL_DIMENSION),
        (Axis.BATCH, Axis.TOKEN, Axis.CHANNEL),
        layout=program.layout,
        causal=program.layout is Layout.SEQUENCE,
        masked=True,
    )
    if program.input_type != expected:
        raise ValueError(
            "GALAXY.1-R2 external input must be FLOAT32 [B,8,48] with canonical axes/layout"
        )


def _infer_program(program: Program, budget: ProgramBudget, *, enforce_budget: bool) -> _Inference:
    if not program.nodes:
        raise ValueError("a program requires at least one physical node")
    if len(program.nodes) > budget.maximum_nodes and enforce_budget:
        raise ValueError("program exceeds node budget")
    parameter_specs = {item.name: item for item in program.parameters}
    state_specs = {item.name: item for item in program.states}
    nodes_by_name = {node.name: node for node in program.nodes}
    if len(nodes_by_name) != len(program.nodes):
        raise ValueError("program node names must be unique")
    ordered = _topological(program.nodes)
    types: dict[str, TensorType] = {}
    effects: dict[str, EffectSignature] = {}
    depths: dict[str, int] = {}
    state_writers: Counter[str] = Counter()
    input_nodes = 0
    referenced_parameters: set[str] = set()
    referenced_states: set[str] = set()
    for node in ordered:
        inputs = tuple(types[name] for name in node.inputs)
        node_type, node_effect = _infer_node(program, node, inputs, parameter_specs, state_specs)
        types[node.name] = node_type
        effects[node.name] = node_effect
        depths[node.name] = 1 + max((depths[name] for name in node.inputs), default=0)
        input_nodes += int(node.op is Op.INPUT)
        if node.op is Op.PARAMETER:
            referenced_parameters.add(cast(str, node.attr("parameter")))
        if node.op in {Op.STATE_READ, Op.STATE_WRITE}:
            slot = cast(str, node.attr("slot"))
            referenced_states.add(slot)
            if node.op is Op.STATE_WRITE:
                state_writers[slot] += 1
    if input_nodes != 1:
        raise ValueError("a physical program must contain exactly one INPUT node")
    if program.output not in types:
        raise ValueError("program output does not exist")
    if types[program.output] != program.input_type:
        raise ValueError("program output must exactly preserve the external [B,8,48] ABI")
    if referenced_parameters != set(parameter_specs):
        raise ValueError("declared parameters must be referenced exactly by the physical graph")
    if referenced_states != set(state_specs):
        raise ValueError("declared state slots must be referenced by the physical graph")
    if any(count > 1 for count in state_writers.values()):
        raise ValueError("a transition cannot stage multiple writes to the same state slot")
    cost = _cost_report(program, types, depths)
    if enforce_budget:
        _enforce_budget(cost, budget)
    return _Inference(types, effects, depths, cost)


def _infer_node(
    program: Program,
    node: Node,
    inputs: tuple[TensorType, ...],
    parameters: Mapping[str, ParameterSpec],
    states: Mapping[str, StateSlotSpec],
) -> tuple[TensorType, EffectSignature]:
    _require_input_count(node, inputs)
    if node.op is Op.INPUT:
        _require_attrs(node, set())
        return program.input_type, EffectSignature()
    if node.op is Op.PARAMETER:
        _require_attrs(node, {"parameter"})
        name = _string_attr(node, "parameter")
        if name not in parameters:
            raise ValueError(f"PARAMETER references unknown parameter: {name}")
        return parameters[name].tensor_type, EffectSignature()
    if node.op is Op.CONSTANT:
        _require_attrs(node, {"dtype", "value"})
        dtype = DType(_string_attr(node, "dtype"))
        value = node.attr("value")
        if dtype is DType.BOOL:
            if not isinstance(value, bool):
                raise TypeError("BOOL constants require boolean values")
        elif isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("floating constants require numeric values")
        return TensorType(dtype, (), ()), EffectSignature()
    if node.op is Op.IDENTITY:
        _require_attrs(node, set())
        return inputs[0], EffectSignature()
    if node.op in _BINARY_FLOAT_OPS:
        allowed = {"epsilon"} if node.op is Op.DIVIDE_SAFE else set()
        _require_attrs(node, allowed)
        _require_same_float_types(node, inputs)
        if node.op is Op.DIVIDE_SAFE:
            _positive_float_attr(node, "epsilon")
        return inputs[0], EffectSignature()
    if node.op in _UNARY_FLOAT_OPS:
        allowed = {"epsilon"} if node.op is Op.LOG_SAFE else set()
        _require_attrs(node, allowed)
        _require_float(node, inputs[0])
        if node.op is Op.LOG_SAFE:
            _positive_float_attr(node, "epsilon")
        return inputs[0], EffectSignature()
    if node.op is Op.MATMUL:
        _require_attrs(node, set())
        return _infer_matmul(node, inputs), EffectSignature()
    if node.op in {Op.REDUCE_SUM, Op.REDUCE_MEAN, Op.REDUCE_MAX}:
        _require_attrs(node, {"axes", "keepdim"})
        _require_float(node, inputs[0])
        return _infer_reduce(node, inputs[0]), EffectSignature()
    if node.op is Op.RESHAPE:
        _require_attrs(node, {"axes", "shape"})
        return _infer_reshape(node, inputs[0]), EffectSignature()
    if node.op is Op.PERMUTE:
        _require_attrs(node, {"order"})
        return _infer_permute(node, inputs[0]), EffectSignature()
    if node.op is Op.UNSQUEEZE:
        _require_attrs(node, {"axis", "axis_name"})
        return _infer_unsqueeze(node, inputs[0]), EffectSignature()
    if node.op is Op.SQUEEZE:
        _require_attrs(node, {"axis"})
        return _infer_squeeze(node, inputs[0]), EffectSignature()
    if node.op is Op.CONCAT:
        _require_attrs(node, {"axis"})
        return _infer_concat(node, inputs), EffectSignature()
    if node.op is Op.SLICE:
        _require_attrs(node, {"axis", "start", "stop"})
        return _infer_slice(node, inputs[0]), EffectSignature()
    if node.op is Op.PAD:
        _require_attrs(node, {"pads", "value"})
        return _infer_pad(node, inputs[0]), EffectSignature()
    if node.op is Op.BROADCAST_TO:
        _require_attrs(node, {"axes", "shape"})
        return _infer_broadcast(node, inputs[0]), EffectSignature()
    if node.op is Op.LAYOUT_CAST:
        _require_attrs(node, {"causal", "layout", "masked"})
        return _infer_layout_cast(node, inputs[0]), EffectSignature()
    if node.op is Op.SHIFT:
        _require_attrs(node, {"dx", "dy", "dt"})
        return _infer_shift(program, node, inputs[0]), EffectSignature()
    if node.op is Op.SELECT:
        _require_attrs(node, set())
        if inputs[0].dtype is not DType.BOOL:
            raise ValueError("SELECT requires a boolean mask")
        if inputs[0].shape != inputs[1].shape or inputs[0].axes != inputs[1].axes:
            raise ValueError("SELECT mask must be explicitly broadcast to the branch shape")
        if inputs[1] != inputs[2]:
            raise ValueError("SELECT branches require identical tensor types")
        return inputs[1], EffectSignature()
    if node.op is Op.STATE_READ:
        _require_attrs(node, {"slot"})
        slot = _string_attr(node, "slot")
        if slot not in states:
            raise ValueError(f"STATE_READ references unknown slot: {slot}")
        return states[slot].tensor_type, EffectSignature(state_reads=(slot,))
    if node.op is Op.STATE_WRITE:
        _require_attrs(node, {"slot"})
        slot = _string_attr(node, "slot")
        if slot not in states:
            raise ValueError(f"STATE_WRITE references unknown slot: {slot}")
        if inputs[0] != states[slot].tensor_type:
            raise ValueError("STATE_WRITE value does not match the state slot type")
        return inputs[0], EffectSignature(state_writes=(slot,))
    if node.op is Op.CALL:
        raise ValueError("CALL must be expanded before type inference")
    raise AssertionError(node.op)


def _require_input_count(node: Node, inputs: tuple[TensorType, ...]) -> None:
    counts: dict[Op, tuple[int, ...]] = {
        Op.INPUT: (0,),
        Op.PARAMETER: (0,),
        Op.CONSTANT: (0,),
        Op.IDENTITY: (1,),
        Op.ADD: (2,),
        Op.SUBTRACT: (2,),
        Op.MULTIPLY: (2,),
        Op.DIVIDE_SAFE: (2,),
        Op.MATMUL: (2,),
        Op.REDUCE_SUM: (1,),
        Op.REDUCE_MEAN: (1,),
        Op.REDUCE_MAX: (1,),
        Op.EXP: (1,),
        Op.LOG_SAFE: (1,),
        Op.SIGMOID: (1,),
        Op.TANH: (1,),
        Op.GELU: (1,),
        Op.RELU: (1,),
        Op.RESHAPE: (1,),
        Op.PERMUTE: (1,),
        Op.UNSQUEEZE: (1,),
        Op.SQUEEZE: (1,),
        Op.CONCAT: tuple(range(2, 17)),
        Op.SLICE: (1,),
        Op.PAD: (1,),
        Op.BROADCAST_TO: (1,),
        Op.LAYOUT_CAST: (1,),
        Op.SHIFT: (1,),
        Op.SELECT: (3,),
        Op.STATE_READ: (0,),
        Op.STATE_WRITE: (1,),
        Op.CALL: tuple(range(1, 17)),
    }
    if len(inputs) not in counts[node.op]:
        raise ValueError(f"{node.op.value} received an invalid input count: {len(inputs)}")


def _require_attrs(node: Node, expected: set[str]) -> None:
    observed = {name for name, _ in node.attrs}
    if observed != expected:
        raise ValueError(
            f"{node.op.value} attributes mismatch: expected={sorted(expected)}, "
            f"observed={sorted(observed)}"
        )


def _require_float(node: Node, tensor_type: TensorType) -> None:
    if tensor_type.dtype not in {DType.FLOAT32, DType.FLOAT64}:
        raise ValueError(f"{node.op.value} requires floating tensors")


def _require_same_float_types(node: Node, inputs: tuple[TensorType, ...]) -> None:
    _require_float(node, inputs[0])
    if len(set(inputs)) != 1:
        raise ValueError(f"{node.op.value} prohibits implicit broadcasting or type promotion")


def _infer_matmul(node: Node, inputs: tuple[TensorType, ...]) -> TensorType:
    left, right = inputs
    _require_float(node, left)
    if left.dtype is not right.dtype or min(left.rank, right.rank) < 2:
        raise ValueError("MATMUL requires equal floating dtypes and rank >=2")
    if left.shape[-1] != right.shape[-2]:
        raise ValueError("MATMUL contraction dimensions do not match")
    left_batch = left.shape[:-2]
    right_batch = right.shape[:-2]
    if (
        left_batch
        and right_batch
        and (left_batch != right_batch or left.axes[:-2] != right.axes[:-2])
    ):
        raise ValueError("MATMUL permits only explicit or identical batch dimensions")
    batch_shape = left_batch if left_batch else right_batch
    batch_axes = left.axes[:-2] if left_batch else right.axes[:-2]
    shape = batch_shape + (left.shape[-2], right.shape[-1])
    axes = batch_axes + (left.axes[-2], right.axes[-1])
    if len(set(axes)) != len(axes):
        raise ValueError("MATMUL output axes must remain semantically unique")
    return TensorType(
        left.dtype,
        shape,
        axes,
        layout=left.layout if Axis.TOKEN in axes else None,
        causal=left.causal if Axis.TOKEN in axes else False,
        masked=left.masked if Axis.TOKEN in axes else False,
    )


def _infer_reduce(node: Node, source: TensorType) -> TensorType:
    axes = _int_tuple_attr(node, "axes")
    keepdim = _bool_attr(node, "keepdim")
    normalized = _normalized_axes(axes, source.rank)
    shape: list[int | str] = []
    semantic_axes: list[Axis] = []
    for index, (dimension, semantic_axis) in enumerate(zip(source.shape, source.axes, strict=True)):
        if index in normalized:
            if keepdim:
                shape.append(1)
                semantic_axes.append(semantic_axis)
        else:
            shape.append(dimension)
            semantic_axes.append(semantic_axis)
    return _derived_type(source, tuple(shape), tuple(semantic_axes))


def _infer_reshape(node: Node, source: TensorType) -> TensorType:
    shape = _shape_attr(node, "shape")
    axes = _axes_attr(node, "axes")
    if len(shape) != len(axes):
        raise ValueError("RESHAPE shape and axes rank mismatch")
    if _symbolic_product(shape) != _symbolic_product(source.shape):
        raise ValueError("RESHAPE must preserve the exact symbolic element count")
    return _derived_type(source, shape, axes)


def _infer_permute(node: Node, source: TensorType) -> TensorType:
    order = _int_tuple_attr(node, "order")
    if tuple(sorted(order)) != tuple(range(source.rank)):
        raise ValueError("PERMUTE order must be a full rank permutation")
    return _derived_type(
        source,
        tuple(source.shape[index] for index in order),
        tuple(source.axes[index] for index in order),
    )


def _infer_unsqueeze(node: Node, source: TensorType) -> TensorType:
    axis = _axis_index(node, "axis", source.rank + 1, allow_endpoint=True)
    axis_name = Axis(_string_attr(node, "axis_name"))
    if axis_name in source.axes:
        raise ValueError("UNSQUEEZE axis semantic role already exists")
    shape = list(source.shape)
    axes = list(source.axes)
    shape.insert(axis, 1)
    axes.insert(axis, axis_name)
    return _derived_type(source, tuple(shape), tuple(axes))


def _infer_squeeze(node: Node, source: TensorType) -> TensorType:
    axis = _axis_index(node, "axis", source.rank)
    if source.shape[axis] != 1:
        raise ValueError("SQUEEZE requires a concrete singleton dimension")
    return _derived_type(
        source,
        source.shape[:axis] + source.shape[axis + 1 :],
        source.axes[:axis] + source.axes[axis + 1 :],
    )


def _infer_concat(node: Node, inputs: tuple[TensorType, ...]) -> TensorType:
    first = inputs[0]
    axis = _axis_index(node, "axis", first.rank)
    total = 0
    for item in inputs:
        if item.dtype is not first.dtype or item.rank != first.rank or item.axes != first.axes:
            raise ValueError("CONCAT inputs require identical dtype/rank/axes")
        for index, dimension in enumerate(item.shape):
            if index != axis and dimension != first.shape[index]:
                raise ValueError("CONCAT non-concatenated dimensions must match")
        dimension = item.shape[axis]
        if not isinstance(dimension, int):
            raise TypeError("CONCAT axis must have a concrete dimension")
        total += dimension
    shape = list(first.shape)
    shape[axis] = total
    return _derived_type(first, tuple(shape), first.axes)


def _infer_slice(node: Node, source: TensorType) -> TensorType:
    axis = _axis_index(node, "axis", source.rank)
    start = _int_attr(node, "start")
    stop = _int_attr(node, "stop")
    dimension = source.shape[axis]
    if not isinstance(dimension, int) or not 0 <= start < stop <= dimension:
        raise ValueError("SLICE requires a concrete in-range half-open interval")
    shape = list(source.shape)
    shape[axis] = stop - start
    return _derived_type(source, tuple(shape), source.axes)


def _infer_pad(node: Node, source: TensorType) -> TensorType:
    pads = _int_tuple_attr(node, "pads")
    if len(pads) != 2 * source.rank or any(value < 0 for value in pads):
        raise ValueError("PAD requires nonnegative before/after entries for every axis")
    shape: list[int | str] = []
    for index, dimension in enumerate(source.shape):
        before, after = pads[2 * index], pads[2 * index + 1]
        if dimension == BATCH_SYMBOL and (before or after):
            raise ValueError("PAD cannot modify the symbolic batch dimension")
        shape.append(dimension if isinstance(dimension, str) else dimension + before + after)
    value = node.attr("value")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("PAD value must be numeric")
    return _derived_type(source, tuple(shape), source.axes)


def _infer_broadcast(node: Node, source: TensorType) -> TensorType:
    shape = _shape_attr(node, "shape")
    axes = _axes_attr(node, "axes")
    if len(shape) != len(axes) or len(shape) < source.rank:
        raise ValueError("BROADCAST_TO target rank is invalid")
    offset = len(shape) - source.rank
    for index, dimension in enumerate(source.shape):
        target = shape[offset + index]
        if dimension != 1 and dimension != target:
            raise ValueError("BROADCAST_TO requires explicit singleton expansion")
        if source.axes[index] != axes[offset + index]:
            raise ValueError("BROADCAST_TO must preserve aligned semantic axes")
    return _derived_type(source, shape, axes)


def _infer_shift(program: Program, node: Node, source: TensorType) -> TensorType:
    if source != program.input_type:
        raise ValueError("SHIFT currently operates only on the canonical external carrier")
    dt = _int_attr(node, "dt")
    dx = _int_attr(node, "dx")
    dy = _int_attr(node, "dy")
    if program.layout is Layout.SET and any((dt, dx, dy)):
        raise ValueError("SET has no permitted geometric movement")
    if program.layout is Layout.SEQUENCE and (dx or dy or dt not in {-2, -1, 0}):
        raise ValueError("SEQUENCE SHIFT must be causal with dt in {-2,-1,0}")
    if program.layout is Layout.GRID and (dt or dx not in {-1, 0, 1} or dy not in {-1, 0, 1}):
        raise ValueError("GRID SHIFT supports a bounded 3x3 neighborhood")
    return source


def _infer_layout_cast(node: Node, source: TensorType) -> TensorType:
    layout = Layout(_string_attr(node, "layout"))
    causal = _bool_attr(node, "causal")
    masked = _bool_attr(node, "masked")
    if source.shape != (BATCH_SYMBOL, TOKEN_COUNT, MODEL_DIMENSION):
        raise ValueError("LAYOUT_CAST is restricted to the external [B,8,48] carrier")
    if source.axes != (Axis.BATCH, Axis.TOKEN, Axis.CHANNEL):
        raise ValueError("LAYOUT_CAST requires canonical external semantic axes")
    if causal != (layout is Layout.SEQUENCE):
        raise ValueError("LAYOUT_CAST causal flag must match the selected layout")
    return TensorType(source.dtype, source.shape, source.axes, layout, causal, masked)


def _cost_report(
    program: Program,
    node_types: Mapping[str, TensorType],
    depths: Mapping[str, int],
) -> CostReport:
    resident = sum(item.tensor_type.element_count() for item in program.parameters)
    trainable = sum(
        item.tensor_type.element_count() for item in program.parameters if item.trainable
    )
    parameter_bytes = sum(item.tensor_type.byte_count() for item in program.parameters)
    state_bytes = sum(item.tensor_type.byte_count(batch_size=1) for item in program.states)
    by_name = {node.name: node for node in program.nodes}
    consumers: Counter[str] = Counter(source for node in program.nodes for source in node.inputs)
    consumers[program.output] += 1
    for node in program.nodes:
        if node.op is Op.STATE_WRITE:
            consumers[node.name] += 1
    live_bytes = 0
    peak_bytes = 0
    macs = 0
    non_mac = 0
    for node in program.nodes:
        tensor_type = node_types[node.name]
        if node.op is not Op.PARAMETER:
            live_bytes += tensor_type.byte_count(batch_size=1)
            peak_bytes = max(peak_bytes, live_bytes)
        if node.op is Op.MATMUL:
            left = node_types[node.inputs[0]]
            output_elements = tensor_type.element_count(batch_size=1)
            reduction = cast(int, left.shape[-1])
            macs += output_elements * reduction
        elif node.op in _BINARY_FLOAT_OPS or node.op in _UNARY_FLOAT_OPS:
            non_mac += tensor_type.element_count(batch_size=1)
        elif node.op in {Op.REDUCE_SUM, Op.REDUCE_MEAN, Op.REDUCE_MAX}:
            reduction_source = node_types[node.inputs[0]]
            non_mac += reduction_source.element_count(batch_size=1)
        for input_name in node.inputs:
            consumers[input_name] -= 1
            if consumers[input_name] == 0 and by_name[input_name].op is not Op.PARAMETER:
                live_bytes -= node_types[input_name].byte_count(batch_size=1)
    return CostReport(
        node_count=len(program.nodes),
        depth=max(depths.values()),
        resident_parameters=resident,
        trainable_parameters=trainable,
        parameter_bytes=parameter_bytes,
        persistent_state_bytes_per_example=state_bytes,
        peak_activation_bytes_per_example=peak_bytes,
        forward_macs_per_example=macs,
        forward_non_mac_flops_per_example=non_mac,
    )


def _enforce_budget(cost: CostReport, budget: ProgramBudget) -> None:
    checks = (
        (cost.node_count, budget.maximum_nodes, "node"),
        (cost.depth, budget.maximum_depth, "depth"),
        (cost.resident_parameters, budget.maximum_parameters, "parameter"),
        (cost.parameter_bytes, budget.maximum_parameter_bytes, "parameter byte"),
        (
            cost.persistent_state_bytes_per_example,
            budget.maximum_state_bytes_per_example,
            "state byte",
        ),
        (cost.forward_macs_per_example, budget.maximum_forward_macs_per_example, "MAC"),
        (
            cost.peak_activation_bytes_per_example,
            budget.maximum_activation_bytes_per_example,
            "activation byte",
        ),
    )
    for observed, maximum, label in checks:
        if observed > maximum:
            raise ValueError(f"program exceeds {label} budget: {observed} > {maximum}")


def _topological(nodes: tuple[Node, ...]) -> tuple[Node, ...]:
    by_name = {node.name: node for node in nodes}
    if len(by_name) != len(nodes):
        raise ValueError("program node names must be unique")
    indegree: dict[str, int] = {}
    consumers: dict[str, list[str]] = {name: [] for name in by_name}
    for node in nodes:
        missing = [name for name in node.inputs if name not in by_name]
        if missing:
            raise ValueError(f"node {node.name} has missing inputs: {missing}")
        indegree[node.name] = len(node.inputs)
        for source in node.inputs:
            consumers[source].append(node.name)
    ready = sorted(name for name, degree in indegree.items() if degree == 0)
    ordered: list[Node] = []
    while ready:
        name = ready.pop(0)
        ordered.append(by_name[name])
        for child in consumers[name]:
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)
        ready.sort()
    if len(ordered) != len(nodes):
        raise ValueError("program contains a combinational cycle")
    return tuple(ordered)


def _string_attr(node: Node, name: str) -> str:
    value = node.attr(name)
    if not isinstance(value, str):
        raise TypeError(f"{node.op.value}.{name} must be a string")
    return value


def _int_attr(node: Node, name: str) -> int:
    value = node.attr(name)
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{node.op.value}.{name} must be an integer")
    return value


def _bool_attr(node: Node, name: str) -> bool:
    value = node.attr(name)
    if not isinstance(value, bool):
        raise TypeError(f"{node.op.value}.{name} must be boolean")
    return value


def _positive_float_attr(node: Node, name: str) -> float:
    value = node.attr(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{node.op.value}.{name} must be numeric")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{node.op.value}.{name} must be positive and finite")
    return result


def _int_tuple_attr(node: Node, name: str) -> tuple[int, ...]:
    value = node.attr(name)
    if not isinstance(value, tuple) or not all(
        isinstance(item, int) and not isinstance(item, bool) for item in value
    ):
        raise TypeError(f"{node.op.value}.{name} must be an integer tuple")
    return cast(tuple[int, ...], value)


def _shape_attr(node: Node, name: str) -> tuple[int | str, ...]:
    value = node.attr(name)
    if not isinstance(value, tuple) or not all(
        (isinstance(item, int) and not isinstance(item, bool)) or item == BATCH_SYMBOL
        for item in value
    ):
        raise TypeError(f"{node.op.value}.{name} must contain positive integers or B")
    result = value
    if any(isinstance(item, int) and item < 1 for item in result):
        raise ValueError(f"{node.op.value}.{name} dimensions must be positive")
    return result


def _axes_attr(node: Node, name: str) -> tuple[Axis, ...]:
    value = node.attr(name)
    if not isinstance(value, tuple) or not all(isinstance(item, str) for item in value):
        raise TypeError(f"{node.op.value}.{name} must be a string tuple")
    return tuple(Axis(item) for item in cast(tuple[str, ...], value))


def _axis_index(node: Node, name: str, rank: int, *, allow_endpoint: bool = False) -> int:
    axis = _int_attr(node, name)
    upper = rank if allow_endpoint else rank - 1
    if not 0 <= axis <= upper:
        raise ValueError(f"{node.op.value}.{name} is outside the tensor rank")
    return axis


def _normalized_axes(axes: tuple[int, ...], rank: int) -> tuple[int, ...]:
    if not axes:
        raise ValueError("reduction axes cannot be empty")
    normalized = tuple(axis + rank if axis < 0 else axis for axis in axes)
    if any(not 0 <= axis < rank for axis in normalized) or len(set(normalized)) != len(normalized):
        raise ValueError("reduction axes must be unique and in range")
    return tuple(sorted(normalized))


def _symbolic_product(shape: tuple[int | str, ...]) -> tuple[int, int]:
    concrete = 1
    batches = 0
    for dimension in shape:
        if dimension == BATCH_SYMBOL:
            batches += 1
        else:
            concrete *= cast(int, dimension)
    return batches, concrete


def _derived_type(
    source: TensorType,
    shape: tuple[int | str, ...],
    axes: tuple[Axis, ...],
) -> TensorType:
    carries_tokens = Axis.TOKEN in axes
    return TensorType(
        source.dtype,
        shape,
        axes,
        layout=source.layout if carries_tokens else None,
        causal=source.causal if carries_tokens else False,
        masked=source.masked if carries_tokens else False,
    )
