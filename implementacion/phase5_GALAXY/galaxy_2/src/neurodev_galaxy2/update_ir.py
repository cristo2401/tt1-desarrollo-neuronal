"""Certified, identity-free optimizer-update physics for GALAXY.2 Gate U."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from enum import StrEnum

import torch
from torch import Tensor

from .contracts import JsonValue, canonical_sha256

UPDATE_PROGRAM_SCHEMA = "phase5-galaxy2-optimizer-update-ir-v1"
UPDATE_VERIFICATION_SCHEMA = "phase5-galaxy2-optimizer-update-verification-v1"
ADAMW_MACS_PER_PARAMETER = 8
# A deliberately conservative, architecture-independent accounting unit.  A
# transcendental/reduction is not allowed to disappear from the budget merely
# because it is not literally a multiply-accumulate.
ADAMW_COMPUTE_UNITS_PER_PARAMETER = 20


class ValueKind(StrEnum):
    VECTOR = "VECTOR"
    SCALAR = "SCALAR"


class UpdateOp(StrEnum):
    PARAMETER = "PARAMETER"
    GRADIENT = "GRADIENT"
    SLOT1 = "SLOT1"
    SLOT2 = "SLOT2"
    STEP = "STEP"
    HYPERGENE = "HYPERGENE"
    CONSTANT = "CONSTANT"
    ADD = "ADD"
    SUBTRACT = "SUBTRACT"
    MULTIPLY = "MULTIPLY"
    DIVIDE_SAFE = "DIVIDE_SAFE"
    NEGATE = "NEGATE"
    ABS = "ABS"
    SIGN = "SIGN"
    SQRT_ABS = "SQRT_ABS"
    LOG1P_ABS = "LOG1P_ABS"
    EXP_CLIPPED = "EXP_CLIPPED"
    TANH = "TANH"
    SIGMOID = "SIGMOID"
    CLIP = "CLIP"
    RMS = "RMS"
    MEAN = "MEAN"
    BROADCAST = "BROADCAST"


@dataclass(frozen=True, slots=True)
class UpdateNode:
    name: str
    op: UpdateOp
    inputs: tuple[str, ...] = ()
    value: float | None = None

    def __post_init__(self) -> None:
        if not self.name or not self.name.replace("_", "").isalnum():
            raise ValueError("update node name must be an identifier")
        if self.value is not None and not math.isfinite(self.value):
            raise ValueError("update node values must be finite")

    def to_dict(self) -> dict[str, JsonValue]:
        return {
            "name": self.name,
            "op": self.op.value,
            "inputs": list(self.inputs),
            "value": self.value,
        }


@dataclass(frozen=True, slots=True)
class OptimizerUpdateProgram:
    name: str
    nodes: tuple[UpdateNode, ...]
    delta_output: str
    slot1_output: str
    slot2_output: str
    schema: str = UPDATE_PROGRAM_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != UPDATE_PROGRAM_SCHEMA:
            raise ValueError("unsupported OptimizerUpdateIR schema")
        if not self.name:
            raise ValueError("update program requires a name")

    def to_dict(self, *, include_name: bool = True) -> dict[str, JsonValue]:
        payload: dict[str, JsonValue] = {
            "schema": self.schema,
            "nodes": [node.to_dict() for node in self.nodes],
            "delta_output": self.delta_output,
            "slot1_output": self.slot1_output,
            "slot2_output": self.slot2_output,
        }
        if include_name:
            payload["name"] = self.name
        return payload


@dataclass(frozen=True, slots=True)
class UpdateBudget:
    maximum_nodes: int = 32
    maximum_slots: int = 2
    maximum_relative_step: float = 0.05
    maximum_macs_ratio_to_adamw: float = 1.5

    def __post_init__(self) -> None:
        if min(self.maximum_nodes, self.maximum_slots) < 1:
            raise ValueError("update integer budgets must be positive")
        if self.maximum_relative_step <= 0.0 or self.maximum_macs_ratio_to_adamw < 1.0:
            raise ValueError("invalid update numeric budget")

    def to_dict(self) -> dict[str, JsonValue]:
        return {
            "maximum_nodes": self.maximum_nodes,
            "maximum_slots": self.maximum_slots,
            "maximum_relative_step": self.maximum_relative_step,
            "maximum_macs_ratio_to_adamw": self.maximum_macs_ratio_to_adamw,
        }


@dataclass(frozen=True, slots=True)
class VerifiedUpdateProgram:
    source: OptimizerUpdateProgram
    canonical: OptimizerUpdateProgram
    kinds: tuple[tuple[str, ValueKind], ...]
    elementwise_macs_per_parameter: int
    non_mac_flops_per_parameter: int
    budget: UpdateBudget
    verification_policy_sha256: str
    schema: str = UPDATE_VERIFICATION_SCHEMA

    @property
    def program_sha256(self) -> str:
        return canonical_sha256(self.canonical.to_dict(include_name=False))

    @property
    def estimated_compute_units_per_parameter(self) -> int:
        return self.elementwise_macs_per_parameter + self.non_mac_flops_per_parameter

    def to_dict(self) -> dict[str, JsonValue]:
        return {
            "schema": self.schema,
            "source_sha256": canonical_sha256(self.source.to_dict()),
            "canonical_program_sha256": self.program_sha256,
            "kinds": {name: kind.value for name, kind in self.kinds},
            "elementwise_macs_per_parameter": self.elementwise_macs_per_parameter,
            "non_mac_flops_per_parameter": self.non_mac_flops_per_parameter,
            "estimated_compute_units_per_parameter": self.estimated_compute_units_per_parameter,
            "budget": self.budget.to_dict(),
            "verification_policy_sha256": self.verification_policy_sha256,
        }


@dataclass(frozen=True, slots=True)
class UpdateInputs:
    parameter: Tensor
    gradient: Tensor
    slot1: Tensor
    slot2: Tensor
    step: float
    hypergene: float

    def __post_init__(self) -> None:
        tensors = (self.parameter, self.gradient, self.slot1, self.slot2)
        if len({tuple(item.shape) for item in tensors}) != 1:
            raise ValueError("update tensors must have exactly equal shapes")
        if len({item.device for item in tensors}) != 1 or len({item.dtype for item in tensors}) != 1:
            raise ValueError("update tensors must share device and dtype")
        if not self.parameter.is_floating_point():
            raise TypeError("OptimizerUpdateIR supports floating tensors only")
        if not all(bool(torch.isfinite(item).all()) for item in tensors):
            raise ValueError("update inputs must be finite")
        if not math.isfinite(self.step) or not math.isfinite(self.hypergene):
            raise ValueError("update scalars must be finite")


@dataclass(frozen=True, slots=True)
class UpdateResult:
    delta: Tensor
    slot1: Tensor
    slot2: Tensor
    relative_step: float
    shielded: bool


def verify_update_program(
    program: OptimizerUpdateProgram,
    *,
    budget: UpdateBudget | None = None,
) -> VerifiedUpdateProgram:
    resolved = UpdateBudget() if budget is None else budget
    if not program.nodes or len(program.nodes) > resolved.maximum_nodes:
        raise ValueError("update program has zero nodes or exceeds its node budget")
    observed: dict[str, ValueKind] = {}
    nodes_by_name: dict[str, UpdateNode] = {}
    macs = 0
    non_macs = 0
    leaves: dict[UpdateOp, int] = {}
    for node in program.nodes:
        if node.name in nodes_by_name:
            raise ValueError("update node names must be unique")
        if any(name not in observed for name in node.inputs):
            raise ValueError("update graph must be topologically ordered")
        input_kinds = tuple(observed[name] for name in node.inputs)
        kind = _infer_update_node(node, input_kinds)
        observed[node.name] = kind
        nodes_by_name[node.name] = node
        if node.op in {UpdateOp.ADD, UpdateOp.SUBTRACT, UpdateOp.MULTIPLY}:
            macs += 1
        elif node.op not in {
            UpdateOp.PARAMETER,
            UpdateOp.GRADIENT,
            UpdateOp.SLOT1,
            UpdateOp.SLOT2,
            UpdateOp.STEP,
            UpdateOp.HYPERGENE,
            UpdateOp.CONSTANT,
            UpdateOp.BROADCAST,
        }:
            non_macs += _NON_MAC_COMPUTE_UNITS[node.op]
        if node.op in {
            UpdateOp.PARAMETER,
            UpdateOp.GRADIENT,
            UpdateOp.SLOT1,
            UpdateOp.SLOT2,
            UpdateOp.STEP,
            UpdateOp.HYPERGENE,
        }:
            leaves[node.op] = leaves.get(node.op, 0) + 1
    if leaves.get(UpdateOp.PARAMETER) != 1 or leaves.get(UpdateOp.GRADIENT) != 1:
        raise ValueError("update program requires one parameter and one gradient leaf")
    if leaves.get(UpdateOp.SLOT1, 0) > 1 or leaves.get(UpdateOp.SLOT2, 0) > 1:
        raise ValueError("update program can read each optimizer slot at most once")
    used_slots = int(leaves.get(UpdateOp.SLOT1, 0) > 0) + int(
        leaves.get(UpdateOp.SLOT2, 0) > 0
    )
    if used_slots > resolved.maximum_slots:
        raise ValueError("update program exceeds its optimizer-slot budget")
    if resolved.maximum_slots == 1 and program.slot2_output != program.slot1_output:
        raise ValueError("one-slot programs must alias slot2_output to slot1_output")
    for output in (program.delta_output, program.slot1_output, program.slot2_output):
        if observed.get(output) is not ValueKind.VECTOR:
            raise ValueError("all update outputs must be vector-valued")
    maximum_compute = math.floor(
        ADAMW_COMPUTE_UNITS_PER_PARAMETER * resolved.maximum_macs_ratio_to_adamw
    )
    if macs + non_macs > maximum_compute:
        raise ValueError("update program exceeds the AdamW-relative total-compute budget")
    canonical = _canonicalize(program)
    policy: dict[str, JsonValue] = {
        "schema": UPDATE_VERIFICATION_SCHEMA,
        "budget": resolved.to_dict(),
        "autograd_gradient_is_given": True,
        "task_identifiers_visible": False,
        "parameter_name_visible": False,
        "maximum_slots": resolved.maximum_slots,
        "total_compute_accounted": True,
        "finite_required": True,
    }
    return VerifiedUpdateProgram(
        program,
        canonical,
        tuple((name, observed[name]) for name in nodes_by_name),
        macs,
        non_macs,
        resolved,
        canonical_sha256(policy),
    )


class UpdateInterpreter:
    def __init__(self, verified: VerifiedUpdateProgram) -> None:
        self.verified = verified

    def __call__(self, inputs: UpdateInputs) -> UpdateResult:
        values: dict[str, Tensor] = {}
        for node in self.verified.canonical.nodes:
            args = tuple(values[name] for name in node.inputs)
            values[node.name] = _execute(node, args, inputs)
        return _guard_result(
            values[self.verified.canonical.delta_output],
            values[self.verified.canonical.slot1_output],
            values[self.verified.canonical.slot2_output],
            inputs.parameter,
            self.verified.budget.maximum_relative_step,
        )


class UpdateBackend:
    """Independent dispatch path used as a differential oracle."""

    def __init__(self, verified: VerifiedUpdateProgram) -> None:
        self.verified = verified

    def step(self, inputs: UpdateInputs) -> UpdateResult:
        env: dict[str, Tensor] = {}
        vector = inputs.parameter
        scalar = vector.new_zeros(())
        for node in self.verified.canonical.nodes:
            args = [env[name] for name in node.inputs]
            op = node.op
            if op is UpdateOp.PARAMETER:
                value = inputs.parameter
            elif op is UpdateOp.GRADIENT:
                value = inputs.gradient
            elif op is UpdateOp.SLOT1:
                value = inputs.slot1
            elif op is UpdateOp.SLOT2:
                value = inputs.slot2
            elif op is UpdateOp.STEP:
                value = scalar.new_tensor(inputs.step)
            elif op is UpdateOp.HYPERGENE:
                value = scalar.new_tensor(inputs.hypergene)
            elif op is UpdateOp.CONSTANT:
                value = scalar.new_tensor(_required_value(node))
            elif op is UpdateOp.ADD:
                value = args[0] + args[1]
            elif op is UpdateOp.SUBTRACT:
                value = args[0] - args[1]
            elif op is UpdateOp.MULTIPLY:
                value = args[0] * args[1]
            elif op is UpdateOp.DIVIDE_SAFE:
                denominator = torch.where(args[1].abs() < 1e-8, args[1].new_full((), 1e-8), args[1])
                value = args[0] / denominator
            elif op is UpdateOp.NEGATE:
                value = -args[0]
            elif op is UpdateOp.ABS:
                value = args[0].abs()
            elif op is UpdateOp.SIGN:
                value = args[0].sign()
            elif op is UpdateOp.SQRT_ABS:
                value = args[0].abs().sqrt()
            elif op is UpdateOp.LOG1P_ABS:
                value = args[0].abs().log1p()
            elif op is UpdateOp.EXP_CLIPPED:
                value = args[0].clamp(-20.0, 20.0).exp()
            elif op is UpdateOp.TANH:
                value = args[0].tanh()
            elif op is UpdateOp.SIGMOID:
                value = args[0].sigmoid()
            elif op is UpdateOp.CLIP:
                bound = abs(_required_value(node))
                value = args[0].clamp(-bound, bound)
            elif op is UpdateOp.RMS:
                value = (args[0].square().mean() + 1e-12).sqrt()
            elif op is UpdateOp.MEAN:
                value = args[0].mean()
            elif op is UpdateOp.BROADCAST:
                value = args[0].expand_as(vector)
            else:  # pragma: no cover - exhaustive enum guard
                raise AssertionError(op)
            env[node.name] = value
        return _guard_result(
            env[self.verified.canonical.delta_output],
            env[self.verified.canonical.slot1_output],
            env[self.verified.canonical.slot2_output],
            inputs.parameter,
            self.verified.budget.maximum_relative_step,
        )


@dataclass(slots=True)
class UpdateTransaction:
    parameter: Tensor
    slot1: Tensor
    slot2: Tensor
    _snapshot: tuple[Tensor, Tensor, Tensor] | None = None

    def begin(self) -> None:
        if self._snapshot is not None:
            raise RuntimeError("update transaction is already active")
        self._snapshot = (
            self.parameter.detach().clone(),
            self.slot1.detach().clone(),
            self.slot2.detach().clone(),
        )

    def apply(self, result: UpdateResult) -> None:
        if self._snapshot is None:
            raise RuntimeError("update transaction has not begun")
        with torch.no_grad():
            self.parameter.add_(result.delta)
            self.slot1.copy_(result.slot1)
            self.slot2.copy_(result.slot2)

    def commit(self) -> str:
        if self._snapshot is None:
            raise RuntimeError("update transaction has not begun")
        self._snapshot = None
        return update_state_sha256(self.parameter, self.slot1, self.slot2)

    def rollback(self) -> str:
        if self._snapshot is None:
            raise RuntimeError("update transaction has not begun")
        with torch.no_grad():
            self.parameter.copy_(self._snapshot[0])
            self.slot1.copy_(self._snapshot[1])
            self.slot2.copy_(self._snapshot[2])
        self._snapshot = None
        return update_state_sha256(self.parameter, self.slot1, self.slot2)


def sgd_reference_program() -> OptimizerUpdateProgram:
    nodes = (
        UpdateNode("w", UpdateOp.PARAMETER),
        UpdateNode("g", UpdateOp.GRADIENT),
        UpdateNode("m1", UpdateOp.SLOT1),
        UpdateNode("m2", UpdateOp.SLOT2),
        UpdateNode("lr", UpdateOp.HYPERGENE),
        UpdateNode("neg_g", UpdateOp.NEGATE, ("g",)),
        UpdateNode("delta", UpdateOp.MULTIPLY, ("neg_g", "lr")),
    )
    return OptimizerUpdateProgram("sealed_sgd_reference", nodes, "delta", "m1", "m2")


def random_update_program(generator: torch.Generator, *, maximum_nodes: int = 16) -> OptimizerUpdateProgram:
    if maximum_nodes < 9 or maximum_nodes > 32:
        raise ValueError("random update maximum_nodes must be in [9, 32]")
    nodes: list[UpdateNode] = [
        UpdateNode("w", UpdateOp.PARAMETER),
        UpdateNode("g", UpdateOp.GRADIENT),
        UpdateNode("m1", UpdateOp.SLOT1),
        UpdateNode("m2", UpdateOp.SLOT2),
        UpdateNode("step", UpdateOp.STEP),
        UpdateNode("h", UpdateOp.HYPERGENE),
    ]
    vector_names = ["w", "g", "m1", "m2"]
    scalar_names = ["step", "h"]
    target_count = 9 + int(torch.randint(maximum_nodes - 8, (), generator=generator).item())
    unary = (UpdateOp.NEGATE, UpdateOp.ABS, UpdateOp.SIGN, UpdateOp.SQRT_ABS, UpdateOp.TANH)
    binary = (UpdateOp.ADD, UpdateOp.SUBTRACT, UpdateOp.MULTIPLY, UpdateOp.DIVIDE_SAFE)
    while len(nodes) < target_count:
        name = f"n{len(nodes):02d}"
        choice = int(torch.randint(4, (), generator=generator).item())
        if choice == 0:
            source = vector_names[int(torch.randint(len(vector_names), (), generator=generator).item())]
            node = UpdateNode(name, unary[int(torch.randint(len(unary), (), generator=generator).item())], (source,))
            vector_names.append(name)
        elif choice == 1:
            left = vector_names[int(torch.randint(len(vector_names), (), generator=generator).item())]
            right_pool = vector_names + scalar_names
            right = right_pool[int(torch.randint(len(right_pool), (), generator=generator).item())]
            node = UpdateNode(name, binary[int(torch.randint(len(binary), (), generator=generator).item())], (left, right))
            vector_names.append(name)
        elif choice == 2:
            source = vector_names[int(torch.randint(len(vector_names), (), generator=generator).item())]
            node = UpdateNode(name, UpdateOp.RMS, (source,))
            scalar_names.append(name)
        else:
            source = scalar_names[int(torch.randint(len(scalar_names), (), generator=generator).item())]
            node = UpdateNode(name, UpdateOp.BROADCAST, (source,))
            vector_names.append(name)
        nodes.append(node)
    delta = vector_names[int(torch.randint(len(vector_names), (), generator=generator).item())]
    next1 = vector_names[int(torch.randint(len(vector_names), (), generator=generator).item())]
    next2 = vector_names[int(torch.randint(len(vector_names), (), generator=generator).item())]
    return OptimizerUpdateProgram("anonymous_update", tuple(nodes), delta, next1, next2)


def random_update_program_probability(
    program: OptimizerUpdateProgram,
    *,
    maximum_nodes: int = 16,
) -> float:
    """Exact mass assigned by ``random_update_program`` to the serialized graph."""

    if maximum_nodes < 9 or maximum_nodes > 32:
        raise ValueError("random update maximum_nodes must be in [9, 32]")
    if not 9 <= len(program.nodes) <= maximum_nodes:
        return 0.0
    expected_leaves = (
        UpdateOp.PARAMETER,
        UpdateOp.GRADIENT,
        UpdateOp.SLOT1,
        UpdateOp.SLOT2,
        UpdateOp.STEP,
        UpdateOp.HYPERGENE,
    )
    if tuple(node.op for node in program.nodes[:6]) != expected_leaves:
        return 0.0
    vector_names = [node.name for node in program.nodes[:4]]
    scalar_names = [node.name for node in program.nodes[4:6]]
    unary = {UpdateOp.NEGATE, UpdateOp.ABS, UpdateOp.SIGN, UpdateOp.SQRT_ABS, UpdateOp.TANH}
    binary = {UpdateOp.ADD, UpdateOp.SUBTRACT, UpdateOp.MULTIPLY, UpdateOp.DIVIDE_SAFE}
    probability = 1.0 / (maximum_nodes - 8)
    for node in program.nodes[6:]:
        if node.op in unary and len(node.inputs) == 1 and node.inputs[0] in vector_names:
            probability *= (1.0 / 4.0) * (1.0 / len(vector_names)) * (1.0 / 5.0)
            vector_names.append(node.name)
        elif (
            node.op in binary
            and len(node.inputs) == 2
            and node.inputs[0] in vector_names
            and node.inputs[1] in vector_names + scalar_names
        ):
            probability *= (
                (1.0 / 4.0)
                * (1.0 / len(vector_names))
                * (1.0 / (len(vector_names) + len(scalar_names)))
                * (1.0 / 4.0)
            )
            vector_names.append(node.name)
        elif node.op is UpdateOp.RMS and len(node.inputs) == 1 and node.inputs[0] in vector_names:
            probability *= (1.0 / 4.0) * (1.0 / len(vector_names))
            scalar_names.append(node.name)
        elif (
            node.op is UpdateOp.BROADCAST
            and len(node.inputs) == 1
            and node.inputs[0] in scalar_names
        ):
            probability *= (1.0 / 4.0) * (1.0 / len(scalar_names))
            vector_names.append(node.name)
        else:
            return 0.0
    if any(output not in vector_names for output in (program.delta_output, program.slot1_output, program.slot2_output)):
        return 0.0
    return probability * (1.0 / len(vector_names)) ** 3


def update_state_sha256(parameter: Tensor, slot1: Tensor, slot2: Tensor) -> str:
    digest = hashlib.sha256()
    for name, tensor in (("parameter", parameter), ("slot1", slot1), ("slot2", slot2)):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def _infer_update_node(node: UpdateNode, inputs: tuple[ValueKind, ...]) -> ValueKind:
    leaves_vector = {UpdateOp.PARAMETER, UpdateOp.GRADIENT, UpdateOp.SLOT1, UpdateOp.SLOT2}
    leaves_scalar = {UpdateOp.STEP, UpdateOp.HYPERGENE, UpdateOp.CONSTANT}
    unary = {
        UpdateOp.NEGATE,
        UpdateOp.ABS,
        UpdateOp.SIGN,
        UpdateOp.SQRT_ABS,
        UpdateOp.LOG1P_ABS,
        UpdateOp.EXP_CLIPPED,
        UpdateOp.TANH,
        UpdateOp.SIGMOID,
        UpdateOp.CLIP,
    }
    if node.op is UpdateOp.CONSTANT:
        if node.value is None:
            raise ValueError("CONSTANT requires a value")
    elif node.op is UpdateOp.CLIP:
        if node.value is None or abs(node.value) <= 0.0:
            raise ValueError("CLIP requires a non-zero finite bound")
    elif node.value is not None:
        raise ValueError(f"{node.op.value} does not accept a value attribute")
    if node.op in leaves_vector:
        _count(node, inputs, 0)
        return ValueKind.VECTOR
    if node.op in leaves_scalar:
        _count(node, inputs, 0)
        return ValueKind.SCALAR
    if node.op in unary:
        _count(node, inputs, 1)
        return inputs[0]
    if node.op in {UpdateOp.RMS, UpdateOp.MEAN}:
        _count(node, inputs, 1)
        if inputs[0] is not ValueKind.VECTOR:
            raise ValueError("reductions require a vector")
        return ValueKind.SCALAR
    if node.op is UpdateOp.BROADCAST:
        _count(node, inputs, 1)
        if inputs[0] is not ValueKind.SCALAR:
            raise ValueError("BROADCAST requires a scalar")
        return ValueKind.VECTOR
    if node.op in {UpdateOp.ADD, UpdateOp.SUBTRACT, UpdateOp.MULTIPLY, UpdateOp.DIVIDE_SAFE}:
        _count(node, inputs, 2)
        if inputs[0] is ValueKind.SCALAR and inputs[1] is ValueKind.VECTOR:
            raise ValueError("binary vector/scalar operations require the vector on the left")
        return ValueKind.VECTOR if ValueKind.VECTOR in inputs else ValueKind.SCALAR
    raise AssertionError(node.op)


def _canonicalize(program: OptimizerUpdateProgram) -> OptimizerUpdateProgram:
    # Program input is already topological. Alpha-renaming removes human/source names.
    rename: dict[str, str] = {}
    nodes: list[UpdateNode] = []
    commutative = {UpdateOp.ADD, UpdateOp.MULTIPLY}
    for index, node in enumerate(program.nodes):
        name = f"n{index:02d}"
        inputs = tuple(rename[item] for item in node.inputs)
        if node.op in commutative:
            inputs = tuple(sorted(inputs))
        nodes.append(UpdateNode(name, node.op, inputs, node.value))
        rename[node.name] = name
    return OptimizerUpdateProgram(
        "canonical_update",
        tuple(nodes),
        rename[program.delta_output],
        rename[program.slot1_output],
        rename[program.slot2_output],
    )


def _execute(node: UpdateNode, args: tuple[Tensor, ...], inputs: UpdateInputs) -> Tensor:
    if node.op is UpdateOp.PARAMETER:
        return inputs.parameter
    if node.op is UpdateOp.GRADIENT:
        return inputs.gradient
    if node.op is UpdateOp.SLOT1:
        return inputs.slot1
    if node.op is UpdateOp.SLOT2:
        return inputs.slot2
    if node.op is UpdateOp.STEP:
        return inputs.parameter.new_tensor(inputs.step)
    if node.op is UpdateOp.HYPERGENE:
        return inputs.parameter.new_tensor(inputs.hypergene)
    if node.op is UpdateOp.CONSTANT:
        return inputs.parameter.new_tensor(_required_value(node))
    if node.op is UpdateOp.ADD:
        return args[0] + args[1]
    if node.op is UpdateOp.SUBTRACT:
        return args[0] - args[1]
    if node.op is UpdateOp.MULTIPLY:
        return args[0] * args[1]
    if node.op is UpdateOp.DIVIDE_SAFE:
        denominator = torch.where(args[1].abs() < 1e-8, args[1].new_full((), 1e-8), args[1])
        return args[0] / denominator
    if node.op is UpdateOp.NEGATE:
        return -args[0]
    if node.op is UpdateOp.ABS:
        return args[0].abs()
    if node.op is UpdateOp.SIGN:
        return args[0].sign()
    if node.op is UpdateOp.SQRT_ABS:
        return args[0].abs().sqrt()
    if node.op is UpdateOp.LOG1P_ABS:
        return args[0].abs().log1p()
    if node.op is UpdateOp.EXP_CLIPPED:
        return args[0].clamp(-20.0, 20.0).exp()
    if node.op is UpdateOp.TANH:
        return args[0].tanh()
    if node.op is UpdateOp.SIGMOID:
        return args[0].sigmoid()
    if node.op is UpdateOp.CLIP:
        bound = abs(_required_value(node))
        return args[0].clamp(-bound, bound)
    if node.op is UpdateOp.RMS:
        return (args[0].square().mean() + 1e-12).sqrt()
    if node.op is UpdateOp.MEAN:
        return args[0].mean()
    if node.op is UpdateOp.BROADCAST:
        return args[0].expand_as(inputs.parameter)
    raise AssertionError(node.op)


def _guard_result(
    delta: Tensor,
    slot1: Tensor,
    slot2: Tensor,
    parameter: Tensor,
    maximum_relative_step: float,
) -> UpdateResult:
    if any(item.shape != parameter.shape for item in (delta, slot1, slot2)):
        raise ValueError("update runtime violated vector output shape")
    if not all(bool(torch.isfinite(item).all()) for item in (delta, slot1, slot2)):
        raise FloatingPointError("update runtime produced NaN or Inf")
    relative = float(delta.norm().item() / (parameter.norm().item() + 1e-12))
    if relative <= maximum_relative_step:
        return UpdateResult(delta, slot1, slot2, relative, False)
    scale = maximum_relative_step / max(relative, 1e-12)
    guarded = delta * scale
    guarded_relative = float(guarded.norm().item() / (parameter.norm().item() + 1e-12))
    return UpdateResult(guarded, slot1, slot2, guarded_relative, True)


def _required_value(node: UpdateNode) -> float:
    if node.value is None:
        raise ValueError(f"{node.op.value} requires a finite value")
    return node.value


def _count(node: UpdateNode, inputs: tuple[ValueKind, ...], expected: int) -> None:
    if len(inputs) != expected:
        raise ValueError(f"{node.op.value} requires {expected} inputs")


_NON_MAC_COMPUTE_UNITS: dict[UpdateOp, int] = {
    UpdateOp.DIVIDE_SAFE: 2,
    UpdateOp.NEGATE: 1,
    UpdateOp.ABS: 1,
    UpdateOp.SIGN: 1,
    UpdateOp.SQRT_ABS: 3,
    UpdateOp.LOG1P_ABS: 8,
    UpdateOp.EXP_CLIPPED: 8,
    UpdateOp.TANH: 3,
    UpdateOp.SIGMOID: 3,
    UpdateOp.CLIP: 2,
    UpdateOp.RMS: 3,
    UpdateOp.MEAN: 2,
}
