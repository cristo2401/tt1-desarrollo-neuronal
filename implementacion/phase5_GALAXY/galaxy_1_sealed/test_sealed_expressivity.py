from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import pytest
import torch
from neurodev_galaxy1.r2.backend import compile_verified, copy_parameters
from neurodev_galaxy1.r2.ir import (
    BATCH_SYMBOL,
    Axis,
    DType,
    InitKind,
    Layout,
    Node,
    Op,
    ParameterSpec,
    Program,
    StateSlotSpec,
    TensorType,
    attrs,
)
from neurodev_galaxy1.r2.runtime import ReferenceInterpreter
from neurodev_galaxy1.r2.verify import VerifiedProgram, verify_program
from torch import Tensor


def _carrier(layout: Layout) -> TensorType:
    return TensorType(
        DType.FLOAT32,
        (BATCH_SYMBOL, 8, 48),
        (Axis.BATCH, Axis.TOKEN, Axis.CHANNEL),
        layout,
        layout is Layout.SEQUENCE,
        True,
    )


def _parameter(
    name: str,
    shape: tuple[int, int],
    axes: tuple[Axis, Axis],
    init: InitKind = InitKind.XAVIER_UNIFORM,
) -> ParameterSpec:
    return ParameterSpec(name, TensorType(DType.FLOAT32, shape, axes), init)


def _parameter_for_matmul(
    verified: VerifiedProgram,
    model: ReferenceInterpreter,
    matmul: Node,
) -> Tensor:
    by_name = {node.name: node for node in verified.physical_program.nodes}
    parameter_node = by_name[matmul.inputs[1]]
    return cast(
        Tensor, model.parameters_by_id[cast(str, parameter_node.attr("parameter"))]
    )


def _compare_with_manual(
    program: Program,
    manual: object,
    *,
    layout: Layout,
    state: dict[str, Tensor] | None = None,
) -> None:
    verified = verify_program(program)
    model = ReferenceInterpreter(verified, initialization_seed=61)
    compiled = compile_verified(verified, initialization_seed=67)
    copy_parameters(model, compiled)
    left = torch.randn(3, 8, 48, requires_grad=True)
    right = left.detach().clone().requires_grad_(True)
    observed = model(left, state).output
    expected = manual(right, verified, model, state)  # type: ignore[operator]
    assert torch.allclose(observed, expected, atol=1e-6, rtol=1e-5)
    observed_compiled, compiled_state = compiled.forward(left.detach(), state)
    assert torch.allclose(observed.detach(), observed_compiled, atol=1e-6, rtol=1e-5)
    observed_gradient = torch.autograd.grad(observed.sum(), left)[0]
    expected_gradient = torch.autograd.grad(expected.sum(), right)[0]
    assert torch.allclose(observed_gradient, expected_gradient, atol=1e-6, rtol=1e-4)
    if state is not None:
        normative = model(left.detach(), state).next_state
        assert normative.keys() == compiled_state.keys()
        for name in normative:
            assert torch.allclose(
                normative[name], compiled_state[name], atol=1e-6, rtol=1e-5
            )
    assert verified.physical_program.layout is layout


def _residual_program() -> Program:
    parameters = (
        _parameter("down", (48, 12), (Axis.CHANNEL, Axis.FEATURE)),
        _parameter("up", (12, 48), (Axis.FEATURE, Axis.CHANNEL)),
    )
    nodes = (
        Node("x", Op.INPUT),
        Node("pd", Op.PARAMETER, attrs=attrs(parameter="down")),
        Node("h", Op.MATMUL, ("x", "pd")),
        Node("a", Op.GELU, ("h",)),
        Node("pu", Op.PARAMETER, attrs=attrs(parameter="up")),
        Node("d", Op.MATMUL, ("a", "pu")),
        Node("y", Op.ADD, ("x", "d")),
    )
    return Program(
        "sealed_residual", Layout.SET, _carrier(Layout.SET), nodes, "y", parameters
    )


def _manual_residual(
    inputs: Tensor,
    verified: VerifiedProgram,
    model: ReferenceInterpreter,
    state: dict[str, Tensor] | None,
) -> Tensor:
    del state
    matmuls = [node for node in verified.physical_program.nodes if node.op is Op.MATMUL]
    first = next(
        node for node in matmuls if verified.type_of(node.name).shape[-1] == 12
    )
    second = next(
        node for node in matmuls if verified.type_of(node.name).shape[-1] == 48
    )
    return inputs + torch.nn.functional.gelu(
        inputs @ _parameter_for_matmul(verified, model, first)
    ) @ _parameter_for_matmul(verified, model, second)


def _local_program(layout: Layout, offsets: Sequence[tuple[int, int, int]]) -> Program:
    parameters: list[ParameterSpec] = []
    nodes: list[Node] = [Node("x", Op.INPUT)]
    transformed: list[str] = []
    for index, (dt, dx, dy) in enumerate(offsets):
        parameter_name = f"kernel.{index}"
        parameters.append(
            _parameter(parameter_name, (48, 48), (Axis.CHANNEL, Axis.FEATURE))
        )
        shifted = f"shift.{index}"
        parameter_node = f"parameter.{index}"
        projected = f"projected.{index}"
        recast = f"recast.{index}"
        nodes.extend(
            (
                Node(shifted, Op.SHIFT, ("x",), attrs=attrs(dt=dt, dx=dx, dy=dy)),
                Node(
                    parameter_node, Op.PARAMETER, attrs=attrs(parameter=parameter_name)
                ),
                Node(projected, Op.MATMUL, (shifted, parameter_node)),
                Node(
                    recast,
                    Op.RESHAPE,
                    (projected,),
                    attrs=attrs(
                        shape=(BATCH_SYMBOL, 8, 48),
                        axes=(Axis.BATCH.value, Axis.TOKEN.value, Axis.CHANNEL.value),
                    ),
                ),
            )
        )
        transformed.append(recast)
    aggregate = transformed[0]
    for index, item in enumerate(transformed[1:], start=1):
        output = f"sum.{index}"
        nodes.append(Node(output, Op.ADD, (aggregate, item)))
        aggregate = output
    return Program(
        f"sealed_local_{layout.value}",
        layout,
        _carrier(layout),
        tuple(nodes),
        aggregate,
        tuple(parameters),
    )


def _manual_shift(inputs: Tensor, layout: Layout, dt: int, dx: int, dy: int) -> Tensor:
    if layout is Layout.SEQUENCE:
        amount = -dt
        return (
            inputs
            if amount == 0
            else torch.nn.functional.pad(inputs[:, :-amount], (0, 0, amount, 0))
        )
    grid = inputs.reshape(inputs.shape[0], 2, 4, 48)
    padded = torch.nn.functional.pad(grid, (0, 0, 1, 1, 1, 1))
    return padded[:, 1 - dy : 3 - dy, 1 - dx : 5 - dx].reshape_as(inputs)


def _manual_local(
    inputs: Tensor,
    verified: VerifiedProgram,
    model: ReferenceInterpreter,
    state: dict[str, Tensor] | None,
) -> Tensor:
    del state
    by_name = {node.name: node for node in verified.physical_program.nodes}
    terms: list[Tensor] = []
    for node in verified.physical_program.nodes:
        if node.op is not Op.MATMUL:
            continue
        shift = by_name[node.inputs[0]]
        terms.append(
            _manual_shift(
                inputs,
                verified.physical_program.layout,
                cast(int, shift.attr("dt")),
                cast(int, shift.attr("dx")),
                cast(int, shift.attr("dy")),
            )
            @ _parameter_for_matmul(verified, model, node)
        )
    result = terms[0]
    for term in terms[1:]:
        result = result + term
    return result


def _attention_program() -> Program:
    parameters = tuple(
        _parameter(name, (48, 48), (Axis.CHANNEL, Axis.FEATURE), InitKind.IDENTITY)
        for name in ("q", "k", "v")
    )
    nodes: list[Node] = [Node("x", Op.INPUT)]
    for name in ("q", "k", "v"):
        nodes.extend(
            (
                Node(f"p.{name}", Op.PARAMETER, attrs=attrs(parameter=name)),
                Node(f"raw.{name}", Op.MATMUL, ("x", f"p.{name}")),
            )
        )
    nodes.extend(
        (
            Node(
                "q4",
                Op.RESHAPE,
                ("raw.q",),
                attrs=attrs(
                    shape=(BATCH_SYMBOL, 8, 4, 12),
                    axes=("BATCH", "QUERY", "HEAD", "FEATURE"),
                ),
            ),
            Node(
                "k4",
                Op.RESHAPE,
                ("raw.k",),
                attrs=attrs(
                    shape=(BATCH_SYMBOL, 8, 4, 12),
                    axes=("BATCH", "KEY", "HEAD", "FEATURE"),
                ),
            ),
            Node(
                "v4",
                Op.RESHAPE,
                ("raw.v",),
                attrs=attrs(
                    shape=(BATCH_SYMBOL, 8, 4, 12),
                    axes=("BATCH", "KEY", "HEAD", "FEATURE"),
                ),
            ),
            Node("qp", Op.PERMUTE, ("q4",), attrs=attrs(order=(0, 2, 1, 3))),
            Node("kp", Op.PERMUTE, ("k4",), attrs=attrs(order=(0, 2, 3, 1))),
            Node("vp", Op.PERMUTE, ("v4",), attrs=attrs(order=(0, 2, 1, 3))),
            Node("score", Op.MATMUL, ("qp", "kp")),
            Node(
                "maximum",
                Op.REDUCE_MAX,
                ("score",),
                attrs=attrs(axes=(3,), keepdim=True),
            ),
            Node(
                "maximum_full",
                Op.BROADCAST_TO,
                ("maximum",),
                attrs=attrs(
                    shape=(BATCH_SYMBOL, 4, 8, 8),
                    axes=("BATCH", "HEAD", "QUERY", "KEY"),
                ),
            ),
            Node("centered", Op.SUBTRACT, ("score", "maximum_full")),
            Node("exponential", Op.EXP, ("centered",)),
            Node(
                "denominator",
                Op.REDUCE_SUM,
                ("exponential",),
                attrs=attrs(axes=(3,), keepdim=True),
            ),
            Node(
                "denominator_full",
                Op.BROADCAST_TO,
                ("denominator",),
                attrs=attrs(
                    shape=(BATCH_SYMBOL, 4, 8, 8),
                    axes=("BATCH", "HEAD", "QUERY", "KEY"),
                ),
            ),
            Node(
                "probability",
                Op.DIVIDE_SAFE,
                ("exponential", "denominator_full"),
                attrs=attrs(epsilon=1e-12),
            ),
            Node("context", Op.MATMUL, ("probability", "vp")),
            Node(
                "context_order",
                Op.PERMUTE,
                ("context",),
                attrs=attrs(order=(0, 2, 1, 3)),
            ),
            Node(
                "tokens",
                Op.RESHAPE,
                ("context_order",),
                attrs=attrs(
                    shape=(BATCH_SYMBOL, 8, 48), axes=("BATCH", "TOKEN", "CHANNEL")
                ),
            ),
            Node(
                "typed",
                Op.LAYOUT_CAST,
                ("tokens",),
                attrs=attrs(layout="SET", causal=False, masked=True),
            ),
        )
    )
    return Program(
        "sealed_attention",
        Layout.SET,
        _carrier(Layout.SET),
        tuple(nodes),
        "typed",
        parameters,
    )


def _manual_attention(
    inputs: Tensor,
    verified: VerifiedProgram,
    model: ReferenceInterpreter,
    state: dict[str, Tensor] | None,
) -> Tensor:
    del verified, model, state
    q = inputs.reshape(inputs.shape[0], 8, 4, 12).permute(0, 2, 1, 3)
    k = inputs.reshape(inputs.shape[0], 8, 4, 12).permute(0, 2, 3, 1)
    v = inputs.reshape(inputs.shape[0], 8, 4, 12).permute(0, 2, 1, 3)
    score = q @ k
    centered = score - score.amax(dim=3, keepdim=True).expand(-1, -1, -1, 8)
    exponential = centered.exp()
    probability = exponential / exponential.sum(dim=3, keepdim=True).expand(
        -1, -1, -1, 8
    )
    return (probability @ v).permute(0, 2, 1, 3).reshape_as(inputs)


def _memory_program() -> Program:
    state_type = TensorType(
        DType.FLOAT32, (BATCH_SYMBOL, 48), (Axis.BATCH, Axis.CHANNEL)
    )
    nodes = (
        Node("x", Op.INPUT),
        Node("summary", Op.REDUCE_MEAN, ("x",), attrs=attrs(axes=(1,), keepdim=False)),
        Node("old", Op.STATE_READ, attrs=attrs(slot="memory")),
        Node("combined", Op.ADD, ("summary", "old")),
        Node("next", Op.TANH, ("combined",)),
        Node("write", Op.STATE_WRITE, ("next",), attrs=attrs(slot="memory")),
        Node(
            "one_token", Op.UNSQUEEZE, ("next",), attrs=attrs(axis=1, axis_name="TOKEN")
        ),
        Node(
            "all_tokens",
            Op.BROADCAST_TO,
            ("one_token",),
            attrs=attrs(
                shape=(BATCH_SYMBOL, 8, 48), axes=("BATCH", "TOKEN", "CHANNEL")
            ),
        ),
        Node(
            "typed",
            Op.LAYOUT_CAST,
            ("all_tokens",),
            attrs=attrs(layout="SEQUENCE", causal=True, masked=True),
        ),
        Node("y", Op.ADD, ("x", "typed")),
    )
    return Program(
        "sealed_memory",
        Layout.SEQUENCE,
        _carrier(Layout.SEQUENCE),
        nodes,
        "y",
        states=(StateSlotSpec("memory", state_type),),
    )


def _manual_memory(
    inputs: Tensor,
    verified: VerifiedProgram,
    model: ReferenceInterpreter,
    state: dict[str, Tensor] | None,
) -> Tensor:
    del verified, model
    assert state is not None
    old = next(iter(state.values()))
    next_state = torch.tanh(inputs.mean(dim=1) + old)
    return inputs + next_state.unsqueeze(1).expand_as(inputs)


def test_sealed_residual_equivalence() -> None:
    _compare_with_manual(_residual_program(), _manual_residual, layout=Layout.SET)


@pytest.mark.parametrize(
    ("layout", "offsets"),
    [
        (Layout.SEQUENCE, ((-2, 0, 0), (-1, 0, 0), (0, 0, 0))),
        (Layout.GRID, tuple((0, dx, dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1))),
    ],
)
def test_sealed_locality_equivalence(
    layout: Layout, offsets: tuple[tuple[int, int, int], ...]
) -> None:
    _compare_with_manual(_local_program(layout, offsets), _manual_local, layout=layout)


def test_sealed_attention_equivalence() -> None:
    _compare_with_manual(_attention_program(), _manual_attention, layout=Layout.SET)


def test_sealed_memory_equivalence_and_state() -> None:
    state = {"s0": torch.randn(3, 48)}
    _compare_with_manual(
        _memory_program(), _manual_memory, layout=Layout.SEQUENCE, state=state
    )
