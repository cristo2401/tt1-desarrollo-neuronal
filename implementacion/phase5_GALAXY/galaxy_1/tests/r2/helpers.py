from __future__ import annotations

from neurodev_galaxy1.r2.ir import (
    BATCH_SYMBOL,
    MODEL_DIMENSION,
    TOKEN_COUNT,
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


def carrier(layout: Layout) -> TensorType:
    return TensorType(
        DType.FLOAT32,
        (BATCH_SYMBOL, TOKEN_COUNT, MODEL_DIMENSION),
        (Axis.BATCH, Axis.TOKEN, Axis.CHANNEL),
        layout=layout,
        causal=layout is Layout.SEQUENCE,
        masked=True,
    )


def zero_branch_program(
    *,
    layout: Layout = Layout.SEQUENCE,
    renamed: bool = False,
    with_identity: bool = False,
) -> Program:
    source = "source_b" if renamed else "source"
    down_node = "weight_down_b" if renamed else "weight_down"
    hidden = "latent_b" if renamed else "latent"
    active = "active_b" if renamed else "active"
    up_node = "weight_up_b" if renamed else "weight_up"
    delta = "delta_b" if renamed else "delta"
    output = "result_b" if renamed else "result"
    down_name = "parameter_down_b" if renamed else "parameter_down"
    up_name = "parameter_up_b" if renamed else "parameter_up"
    parameters = (
        ParameterSpec(
            down_name,
            TensorType(DType.FLOAT32, (48, 12), (Axis.CHANNEL, Axis.FEATURE)),
        ),
        ParameterSpec(
            up_name,
            TensorType(DType.FLOAT32, (12, 48), (Axis.FEATURE, Axis.CHANNEL)),
            init=InitKind.ZERO,
        ),
    )
    nodes = [
        Node(source, Op.INPUT),
        Node(down_node, Op.PARAMETER, attrs=attrs(parameter=down_name)),
        Node(hidden, Op.MATMUL, (source, down_node)),
        Node(active, Op.GELU, (hidden,)),
        Node(up_node, Op.PARAMETER, attrs=attrs(parameter=up_name)),
        Node(delta, Op.MATMUL, (active, up_node)),
    ]
    branch = delta
    if with_identity:
        branch = "identity_b" if renamed else "identity"
        nodes.append(Node(branch, Op.IDENTITY, (delta,)))
    nodes.append(Node(output, Op.ADD, (source, branch)))
    if renamed:
        # The canonicalizer must ignore independent declaration order.
        nodes = [nodes[1], nodes[4], nodes[0], nodes[2], nodes[3], *nodes[5:]]
    return Program(
        "anonymous_program_b" if renamed else "anonymous_program",
        layout,
        carrier(layout),
        tuple(nodes),
        output,
        parameters,
    )


def state_transition_program() -> Program:
    state_type = TensorType(
        DType.FLOAT32,
        (BATCH_SYMBOL, MODEL_DIMENSION),
        (Axis.BATCH, Axis.CHANNEL),
    )
    nodes = (
        Node("input", Op.INPUT),
        Node("pooled", Op.REDUCE_MEAN, ("input",), attrs=attrs(axes=(1,), keepdim=False)),
        Node("old", Op.STATE_READ, attrs=attrs(slot="memory")),
        Node("proposal", Op.ADD, ("pooled", "old")),
        Node("bounded", Op.TANH, ("proposal",)),
        Node("write", Op.STATE_WRITE, ("bounded",), attrs=attrs(slot="memory")),
    )
    return Program(
        "state_transition",
        Layout.SEQUENCE,
        carrier(Layout.SEQUENCE),
        nodes,
        "input",
        states=(StateSlotSpec("memory", state_type),),
    )
