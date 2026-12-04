"""Independent lowering to a PyTorch FX graph and optional torch.compile backend."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

import torch
from torch import Tensor, fx, nn
from torch.nn import functional

from .ir import BATCH_SYMBOL, DType, InitKind, Layout, Node, Op, canonical_json
from .verify import VerifiedProgram


class BackendError(RuntimeError):
    """Lowering or execution did not preserve the verified contract."""


class _LoweredModule(nn.Module):
    def __init__(self, verified: VerifiedProgram, *, initialization_seed: int) -> None:
        super().__init__()
        self.verified = verified
        self.layout = verified.physical_program.layout
        self.state_order = tuple(item.name for item in verified.physical_program.states)
        self.parameters_by_id = nn.ParameterDict()
        generator = torch.Generator(device="cpu").manual_seed(initialization_seed)
        for specification in verified.physical_program.parameters:
            shape = tuple(cast(int, item) for item in specification.tensor_type.shape)
            value = torch.empty(shape, dtype=_torch_dtype(specification.tensor_type.dtype))
            if specification.init is InitKind.ZERO:
                value.zero_()
            elif specification.init is InitKind.ONE:
                value.fill_(1.0)
            elif specification.init is InitKind.IDENTITY:
                value = torch.eye(shape[0], dtype=value.dtype)
            elif value.ndim >= 2:
                nn.init.xavier_uniform_(value, generator=generator)
            else:
                bound = 1.0 / math.sqrt(max(1, value.numel()))
                value.uniform_(-bound, bound, generator=generator)
            self.parameters_by_id[specification.name] = nn.Parameter(
                value, requires_grad=specification.trainable
            )

    def forward(self, inputs: Tensor, state_values: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
        state = {name: state_values[index] for index, name in enumerate(self.state_order)}
        next_state = dict(state)
        values: dict[str, Tensor] = {}
        for node in self.verified.physical_program.nodes:
            node_inputs = tuple(values[name] for name in node.inputs)
            value = self._lower(node, node_inputs, inputs, state)
            values[node.name] = value
            if node.op is Op.STATE_WRITE:
                next_state[cast(str, node.attr("slot"))] = value
        return (values[self.verified.physical_program.output],) + tuple(
            next_state[name] for name in self.state_order
        )

    def _lower(
        self,
        node: Node,
        values: tuple[Tensor, ...],
        external_input: Tensor,
        state: Mapping[str, Tensor],
    ) -> Tensor:
        if node.op is Op.INPUT:
            return external_input
        if node.op is Op.PARAMETER:
            return cast(Tensor, self.parameters_by_id[cast(str, node.attr("parameter"))])
        if node.op is Op.CONSTANT:
            return external_input.new_tensor(
                node.attr("value"), dtype=_torch_dtype(DType(cast(str, node.attr("dtype"))))
            )
        if node.op is Op.IDENTITY:
            return values[0]
        if node.op is Op.ADD:
            return torch.add(values[0], values[1])
        if node.op is Op.SUBTRACT:
            return torch.sub(values[0], values[1])
        if node.op is Op.MULTIPLY:
            return torch.mul(values[0], values[1])
        if node.op is Op.DIVIDE_SAFE:
            epsilon = float(cast(int | float, node.attr("epsilon")))
            replacement = torch.where(values[1] < 0, -epsilon, epsilon)
            denominator = torch.where(values[1].abs() < epsilon, replacement, values[1])
            return torch.div(values[0], denominator)
        if node.op is Op.MATMUL:
            return torch.matmul(values[0], values[1])
        if node.op is Op.REDUCE_SUM:
            return torch.sum(
                values[0],
                dim=cast(tuple[int, ...], node.attr("axes")),
                keepdim=cast(bool, node.attr("keepdim")),
            )
        if node.op is Op.REDUCE_MEAN:
            return torch.mean(
                values[0],
                dim=cast(tuple[int, ...], node.attr("axes")),
                keepdim=cast(bool, node.attr("keepdim")),
            )
        if node.op is Op.REDUCE_MAX:
            return torch.amax(
                values[0],
                dim=cast(tuple[int, ...], node.attr("axes")),
                keepdim=cast(bool, node.attr("keepdim")),
            )
        if node.op is Op.EXP:
            return torch.exp(values[0])
        if node.op is Op.LOG_SAFE:
            return torch.log(values[0].clamp_min(float(cast(int | float, node.attr("epsilon")))))
        if node.op is Op.SIGMOID:
            return torch.sigmoid(values[0])
        if node.op is Op.TANH:
            return torch.tanh(values[0])
        if node.op is Op.GELU:
            return functional.gelu(values[0])
        if node.op is Op.RELU:
            return torch.relu(values[0])
        if node.op is Op.RESHAPE:
            shape = tuple(
                external_input.shape[0] if item == BATCH_SYMBOL else cast(int, item)
                for item in cast(tuple[int | str, ...], node.attr("shape"))
            )
            return torch.reshape(values[0], shape)
        if node.op is Op.PERMUTE:
            return values[0].permute(cast(tuple[int, ...], node.attr("order")))
        if node.op is Op.UNSQUEEZE:
            return torch.unsqueeze(values[0], cast(int, node.attr("axis")))
        if node.op is Op.SQUEEZE:
            return torch.squeeze(values[0], cast(int, node.attr("axis")))
        if node.op is Op.CONCAT:
            return torch.cat(values, dim=cast(int, node.attr("axis")))
        if node.op is Op.SLICE:
            slices = [slice(None)] * values[0].ndim
            slices[cast(int, node.attr("axis"))] = slice(
                cast(int, node.attr("start")), cast(int, node.attr("stop"))
            )
            return values[0][tuple(slices)]
        if node.op is Op.PAD:
            pads = cast(tuple[int, ...], node.attr("pads"))
            pairs = [(pads[index], pads[index + 1]) for index in range(0, len(pads), 2)]
            torch_pads = tuple(item for pair in reversed(pairs) for item in pair)
            return functional.pad(
                values[0], torch_pads, value=float(cast(int | float, node.attr("value")))
            )
        if node.op is Op.BROADCAST_TO:
            shape = tuple(
                external_input.shape[0] if item == BATCH_SYMBOL else cast(int, item)
                for item in cast(tuple[int | str, ...], node.attr("shape"))
            )
            return values[0].expand(shape)
        if node.op is Op.LAYOUT_CAST:
            return values[0]
        if node.op is Op.SHIFT:
            return _lowered_shift(
                values[0],
                self.layout,
                dt=cast(int, node.attr("dt")),
                dx=cast(int, node.attr("dx")),
                dy=cast(int, node.attr("dy")),
            )
        if node.op is Op.SELECT:
            return torch.where(values[0], values[1], values[2])
        if node.op is Op.STATE_READ:
            return state[cast(str, node.attr("slot"))]
        if node.op is Op.STATE_WRITE:
            return values[0]
        raise AssertionError(node.op)


@dataclass(slots=True)
class CompiledArtifact:
    verified: VerifiedProgram
    graph_module: fx.GraphModule
    backend_sha256: str
    state_order: tuple[str, ...]
    compile_options: dict[str, bool | str]
    _optimized: Any | None = None

    def state_dict(self) -> dict[str, Tensor]:
        return dict(self.graph_module.state_dict())

    def load_state_dict(self, state: Mapping[str, Tensor]) -> None:
        self.graph_module.load_state_dict(dict(state), strict=True)

    def enable_torch_compile(self) -> None:
        if self._optimized is None:
            self._optimized = torch.compile(self.graph_module, fullgraph=True, dynamic=False)

    def forward(
        self,
        inputs: Tensor,
        state: Mapping[str, Tensor] | None = None,
        *,
        optimized: bool = False,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        state_values = _backend_state(self.verified, inputs, state)
        runner = self._optimized if optimized else self.graph_module
        if optimized and runner is None:
            self.enable_torch_compile()
            runner = self._optimized
        if runner is None:  # pragma: no cover - guarded above
            raise AssertionError("torch.compile did not return a runner")
        result = cast(tuple[Tensor, ...], runner(inputs, state_values))
        if len(result) != 1 + len(self.state_order):
            raise BackendError("compiled backend returned an invalid state tuple")
        output = result[0]
        if output.shape != inputs.shape or output.dtype != inputs.dtype:
            raise BackendError("compiled backend violated the external ABI")
        return output, {name: result[index + 1] for index, name in enumerate(self.state_order)}


def compile_verified(
    verified: VerifiedProgram,
    *,
    initialization_seed: int = 0,
) -> CompiledArtifact:
    if initialization_seed < 0:
        raise ValueError("initialization_seed cannot be negative")
    lowered = _LoweredModule(verified, initialization_seed=initialization_seed)
    try:
        graph_module = fx.symbolic_trace(lowered)
    except Exception as error:
        raise BackendError("FX lowering failed") from error
    observed_parameters = sum(parameter.numel() for parameter in graph_module.parameters())
    if observed_parameters != verified.cost.resident_parameters:
        raise BackendError(
            "backend parameter manifest mismatch: "
            f"static={verified.cost.resident_parameters}, observed={observed_parameters}"
        )
    options: dict[str, bool | str] = {
        "fx": True,
        "torch_compile_available": hasattr(torch, "compile"),
        "dynamic": False,
        "fullgraph": True,
    }
    payload = {
        "program_sha256": verified.program_sha256,
        "torch_version": torch.__version__,
        "graph": str(graph_module.graph),
        "options": options,
    }
    digest = hashlib.sha256(
        canonical_json(cast(dict[str, Any], payload)).encode("utf-8")
    ).hexdigest()
    return CompiledArtifact(
        verified,
        graph_module,
        digest,
        tuple(item.name for item in verified.physical_program.states),
        options,
    )


def copy_parameters(source: nn.Module, target: CompiledArtifact) -> None:
    """Copy an independently initialized oracle state into the compiled artifact."""

    source_state = source.state_dict()
    target_state = target.graph_module.state_dict()
    source_by_suffix = {
        name.split("parameters_by_id.", 1)[-1]: value for name, value in source_state.items()
    }
    remapped: dict[str, Tensor] = {}
    for name in target_state:
        suffix = name.split("parameters_by_id.", 1)[-1]
        if suffix not in source_by_suffix:
            raise BackendError(f"compiled parameter {name} has no oracle counterpart")
        remapped[name] = source_by_suffix[suffix].detach().clone()
    target.graph_module.load_state_dict(remapped, strict=True)


def _backend_state(
    verified: VerifiedProgram,
    inputs: Tensor,
    state: Mapping[str, Tensor] | None,
) -> tuple[Tensor, ...]:
    source = {} if state is None else dict(state)
    expected = {item.name for item in verified.physical_program.states}
    if set(source) - expected:
        raise BackendError("compiled backend received unknown state slots")
    values: list[Tensor] = []
    for specification in verified.physical_program.states:
        shape = tuple(
            inputs.shape[0] if item == BATCH_SYMBOL else cast(int, item)
            for item in specification.tensor_type.shape
        )
        if specification.name in source:
            value = source[specification.name]
            if value.shape != shape or value.device != inputs.device or value.dtype != inputs.dtype:
                raise BackendError("compiled backend state violates shape/device/dtype")
        else:
            fill = 0.0 if specification.init is InitKind.ZERO else 1.0
            value = torch.full(shape, fill, dtype=inputs.dtype, device=inputs.device)
        values.append(value)
    return tuple(values)


def _lowered_shift(value: Tensor, layout: Layout, *, dt: int, dx: int, dy: int) -> Tensor:
    if layout is Layout.SET or (dt == 0 and dx == 0 and dy == 0):
        return value
    if layout is Layout.SEQUENCE:
        amount = -dt
        return functional.pad(value[:, :-amount], (0, 0, amount, 0))
    grid = value.reshape(value.shape[0], 2, 4, value.shape[-1])
    padded = functional.pad(grid, (0, 0, 1, 1, 1, 1))
    shifted = padded[:, 1 - dy : 3 - dy, 1 - dx : 5 - dx]
    return shifted.reshape_as(value)


def _torch_dtype(value: DType) -> torch.dtype:
    return {DType.BOOL: torch.bool, DType.FLOAT32: torch.float32, DType.FLOAT64: torch.float64}[
        value
    ]
