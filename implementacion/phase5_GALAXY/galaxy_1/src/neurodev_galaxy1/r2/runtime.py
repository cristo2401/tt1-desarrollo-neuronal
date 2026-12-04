"""Normative eager semantics for verified GALAXY.1-R2 programs."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import cast

import torch
from torch import Tensor, nn
from torch.nn import functional

from .ir import BATCH_SYMBOL, DType, InitKind, Layout, Node, Op, StateSlotSpec, TensorType
from .verify import VerifiedProgram


class ExecutionError(RuntimeError):
    """The normative runtime observed a contract violation."""


@dataclass(frozen=True, slots=True)
class TraceEntry:
    node: str
    op: str
    shape: tuple[int, ...]
    dtype: str
    finite: bool
    tensor_sha256: str


@dataclass(frozen=True, slots=True)
class ExecutionResult:
    output: Tensor
    next_state: dict[str, Tensor]
    trace: tuple[TraceEntry, ...]
    state_writes: int


class ReferenceInterpreter(nn.Module):
    """Small, readable and independent semantic oracle.

    State is explicit.  The module owns parameters, but every call receives the
    previous state and returns the staged next state without mutating the caller.
    """

    def __init__(self, verified: VerifiedProgram, *, initialization_seed: int = 0) -> None:
        super().__init__()
        if initialization_seed < 0:
            raise ValueError("initialization_seed cannot be negative")
        self.verified = verified
        self.parameters_by_id = nn.ParameterDict()
        generator = torch.Generator(device="cpu").manual_seed(initialization_seed)
        for specification in verified.physical_program.parameters:
            value = _initialized_tensor(specification.tensor_type, specification.init, generator)
            parameter = nn.Parameter(value, requires_grad=specification.trainable)
            self.parameters_by_id[specification.name] = parameter

    def forward(
        self,
        inputs: Tensor,
        state: Mapping[str, Tensor] | None = None,
        *,
        frozen: bool = False,
        record_trace: bool = False,
        require_finite: bool = True,
    ) -> ExecutionResult:
        _validate_runtime_input(inputs, self.verified.physical_program.input_type)
        resolved_state = _prepare_state(
            self.verified.physical_program.states,
            state,
            batch_size=inputs.shape[0],
            device=inputs.device,
            dtype=inputs.dtype,
        )
        staged = {name: value for name, value in resolved_state.items()}
        values: dict[str, Tensor] = {}
        trace: list[TraceEntry] = []
        writes = 0
        for node in self.verified.physical_program.nodes:
            if frozen and node.op is Op.STATE_WRITE:
                raise ExecutionError("frozen execution prohibits state writes")
            value = self._execute_node(node, values, inputs, resolved_state)
            if (
                require_finite
                and value.is_floating_point()
                and not bool(torch.isfinite(value).all())
            ):
                raise ExecutionError(f"node {node.name} produced NaN or Inf")
            values[node.name] = value
            if node.op is Op.STATE_WRITE:
                slot = cast(str, node.attr("slot"))
                staged[slot] = value
                writes += 1
            if record_trace:
                trace.append(_trace_entry(node, value))
        output = values[self.verified.physical_program.output]
        _validate_runtime_output(output, inputs)
        return ExecutionResult(output, staged, tuple(trace), writes)

    def _execute_node(
        self,
        node: Node,
        values: Mapping[str, Tensor],
        external_input: Tensor,
        state: Mapping[str, Tensor],
    ) -> Tensor:
        inputs = tuple(values[name] for name in node.inputs)
        if node.op is Op.INPUT:
            return external_input
        if node.op is Op.PARAMETER:
            return cast(Tensor, self.parameters_by_id[cast(str, node.attr("parameter"))])
        if node.op is Op.CONSTANT:
            dtype = _torch_dtype(DType(cast(str, node.attr("dtype"))))
            return torch.tensor(node.attr("value"), dtype=dtype, device=external_input.device)
        if node.op is Op.IDENTITY:
            return inputs[0]
        if node.op is Op.ADD:
            return inputs[0] + inputs[1]
        if node.op is Op.SUBTRACT:
            return inputs[0] - inputs[1]
        if node.op is Op.MULTIPLY:
            return inputs[0] * inputs[1]
        if node.op is Op.DIVIDE_SAFE:
            epsilon = float(cast(int | float, node.attr("epsilon")))
            denominator = _safe_denominator(inputs[1], epsilon)
            return inputs[0] / denominator
        if node.op is Op.MATMUL:
            return torch.matmul(inputs[0], inputs[1])
        if node.op is Op.REDUCE_SUM:
            return torch.sum(
                inputs[0],
                dim=cast(tuple[int, ...], node.attr("axes")),
                keepdim=cast(bool, node.attr("keepdim")),
            )
        if node.op is Op.REDUCE_MEAN:
            return torch.mean(
                inputs[0],
                dim=cast(tuple[int, ...], node.attr("axes")),
                keepdim=cast(bool, node.attr("keepdim")),
            )
        if node.op is Op.REDUCE_MAX:
            return torch.amax(
                inputs[0],
                dim=cast(tuple[int, ...], node.attr("axes")),
                keepdim=cast(bool, node.attr("keepdim")),
            )
        if node.op is Op.EXP:
            return torch.exp(inputs[0])
        if node.op is Op.LOG_SAFE:
            epsilon = float(cast(int | float, node.attr("epsilon")))
            return torch.log(inputs[0].clamp_min(epsilon))
        if node.op is Op.SIGMOID:
            return torch.sigmoid(inputs[0])
        if node.op is Op.TANH:
            return torch.tanh(inputs[0])
        if node.op is Op.GELU:
            return functional.gelu(inputs[0])
        if node.op is Op.RELU:
            return torch.relu(inputs[0])
        if node.op is Op.RESHAPE:
            shape = _concrete_shape(cast(tuple[int | str, ...], node.attr("shape")), inputs[0])
            return torch.reshape(inputs[0], shape)
        if node.op is Op.PERMUTE:
            return inputs[0].permute(cast(tuple[int, ...], node.attr("order")))
        if node.op is Op.UNSQUEEZE:
            return torch.unsqueeze(inputs[0], cast(int, node.attr("axis")))
        if node.op is Op.SQUEEZE:
            return torch.squeeze(inputs[0], cast(int, node.attr("axis")))
        if node.op is Op.CONCAT:
            return torch.cat(inputs, dim=cast(int, node.attr("axis")))
        if node.op is Op.SLICE:
            return _slice_tensor(
                inputs[0],
                cast(int, node.attr("axis")),
                cast(int, node.attr("start")),
                cast(int, node.attr("stop")),
            )
        if node.op is Op.PAD:
            return functional.pad(
                inputs[0],
                _torch_pad(cast(tuple[int, ...], node.attr("pads"))),
                value=float(cast(int | float, node.attr("value"))),
            )
        if node.op is Op.BROADCAST_TO:
            shape = _concrete_shape(cast(tuple[int | str, ...], node.attr("shape")), external_input)
            return inputs[0].expand(shape)
        if node.op is Op.LAYOUT_CAST:
            return inputs[0]
        if node.op is Op.SHIFT:
            return _shift(
                inputs[0],
                self.verified.physical_program.layout,
                dt=cast(int, node.attr("dt")),
                dx=cast(int, node.attr("dx")),
                dy=cast(int, node.attr("dy")),
            )
        if node.op is Op.SELECT:
            return torch.where(inputs[0], inputs[1], inputs[2])
        if node.op is Op.STATE_READ:
            return state[cast(str, node.attr("slot"))]
        if node.op is Op.STATE_WRITE:
            return inputs[0]
        if node.op is Op.CALL:  # pragma: no cover - rejected by verifier
            raise AssertionError("verified program retained CALL")
        raise AssertionError(node.op)


def _initialized_tensor(
    tensor_type: TensorType,
    initialization: InitKind,
    generator: torch.Generator,
) -> Tensor:
    shape = tuple(cast(int, dimension) for dimension in tensor_type.shape)
    value = torch.empty(shape, dtype=_torch_dtype(tensor_type.dtype))
    if initialization is InitKind.ZERO:
        return value.zero_()
    if initialization is InitKind.ONE:
        return value.fill_(1.0)
    if initialization is InitKind.IDENTITY:
        return torch.eye(shape[0], dtype=value.dtype)
    if value.ndim >= 2:
        nn.init.xavier_uniform_(value, generator=generator)
    else:
        bound = 1.0 / math.sqrt(max(1, value.numel()))
        value.uniform_(-bound, bound, generator=generator)
    return value


def _prepare_state(
    specifications: tuple[StateSlotSpec, ...],
    observed: Mapping[str, Tensor] | None,
    *,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Tensor]:
    source = {} if observed is None else dict(observed)
    expected = {item.name for item in specifications}
    unexpected = set(source) - expected
    if unexpected:
        raise ExecutionError(f"runtime received unknown state slots: {sorted(unexpected)}")
    resolved: dict[str, Tensor] = {}
    for specification in specifications:
        shape = tuple(
            batch_size if dimension == BATCH_SYMBOL else cast(int, dimension)
            for dimension in specification.tensor_type.shape
        )
        if specification.name in source:
            value = source[specification.name]
            if tuple(value.shape) != shape or value.device != device or value.dtype != dtype:
                raise ExecutionError(f"state slot {specification.name} violates shape/device/dtype")
            resolved[specification.name] = value
        else:
            fill = 0.0 if specification.init is InitKind.ZERO else 1.0
            resolved[specification.name] = torch.full(shape, fill, dtype=dtype, device=device)
    return resolved


def _validate_runtime_input(value: Tensor, specification: TensorType) -> None:
    expected = tuple(
        value.shape[0] if dimension == BATCH_SYMBOL else cast(int, dimension)
        for dimension in specification.shape
    )
    if tuple(value.shape) != expected:
        raise ExecutionError(
            f"input shape mismatch: expected={expected}, observed={tuple(value.shape)}"
        )
    if value.dtype != _torch_dtype(specification.dtype):
        raise ExecutionError("input dtype does not match the verified external ABI")


def _validate_runtime_output(output: Tensor, inputs: Tensor) -> None:
    if (
        output.shape != inputs.shape
        or output.dtype != inputs.dtype
        or output.device != inputs.device
    ):
        raise ExecutionError("program changed the external shape/dtype/device ABI")


def _torch_dtype(value: DType) -> torch.dtype:
    return {DType.BOOL: torch.bool, DType.FLOAT32: torch.float32, DType.FLOAT64: torch.float64}[
        value
    ]


def _concrete_shape(shape: tuple[int | str, ...], reference: Tensor) -> tuple[int, ...]:
    return tuple(
        reference.shape[0] if dimension == BATCH_SYMBOL else cast(int, dimension)
        for dimension in shape
    )


def _safe_denominator(value: Tensor, epsilon: float) -> Tensor:
    replacement = torch.where(value < 0, -epsilon, epsilon)
    return torch.where(value.abs() < epsilon, replacement, value)


def _slice_tensor(value: Tensor, axis: int, start: int, stop: int) -> Tensor:
    slices = [slice(None)] * value.ndim
    slices[axis] = slice(start, stop)
    return value[tuple(slices)]


def _torch_pad(pads: tuple[int, ...]) -> tuple[int, ...]:
    pairs = [(pads[index], pads[index + 1]) for index in range(0, len(pads), 2)]
    return tuple(item for pair in reversed(pairs) for item in pair)


def _shift(value: Tensor, layout: Layout, *, dt: int, dx: int, dy: int) -> Tensor:
    if layout is Layout.SET or (dt == 0 and dx == 0 and dy == 0):
        return value
    if layout is Layout.SEQUENCE:
        amount = -dt
        if amount == 0:
            return value
        return functional.pad(value[:, :-amount], (0, 0, amount, 0))
    grid = value.reshape(value.shape[0], 2, 4, value.shape[-1])
    padded = functional.pad(grid, (0, 0, 1, 1, 1, 1))
    start_y = 1 - dy
    start_x = 1 - dx
    shifted = padded[:, start_y : start_y + 2, start_x : start_x + 4]
    return shifted.reshape_as(value)


def _trace_entry(node: Node, value: Tensor) -> TraceEntry:
    tensor = value.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(tensor.dtype).encode("ascii"))
    digest.update(repr(tuple(tensor.shape)).encode("ascii"))
    digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return TraceEntry(
        node=node.name,
        op=node.op.value,
        shape=tuple(value.shape),
        dtype=str(value.dtype),
        finite=not value.is_floating_point() or bool(torch.isfinite(value).all()),
        tensor_sha256=digest.hexdigest(),
    )
