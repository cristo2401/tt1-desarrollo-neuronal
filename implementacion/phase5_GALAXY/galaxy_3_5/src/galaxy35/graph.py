"""Identifier-free features of the certified physical dependency graph."""

from __future__ import annotations

import math
from collections import defaultdict

from galaxy2_r14.core import verified_from
from neurodev_galaxy2.r2_api import Axis, DType, InitKind, Layout, Op

OPS = tuple(x.value for x in Op)
AXES = tuple(x.value for x in Axis)
ATTRS = (
    "axis",
    "offset",
    "amount",
    "start",
    "stop",
    "step",
    "dim",
    "value",
    "epsilon",
    "dt",
    "dx",
    "dy",
    "keepdim",
)
EDGE_TYPES = ("operand_0", "operand_1", "operand_other", "temporal", "shared_parameter")


def signed_log(x):
    return math.copysign(math.log1p(abs(float(x))), float(x))


def encode(row):
    v = verified_from(row)
    program = v.physical_program
    nodes = list(program.nodes)
    index = {node.name: i for i, node in enumerate(nodes)}
    features, edges, reads, writes, parameters = (
        [],
        [],
        defaultdict(list),
        defaultdict(list),
        defaultdict(list),
    )
    for i, node in enumerate(nodes):
        t = v.type_of(node.name)
        attrs = dict(node.attrs)
        values = [float(node.op.value == op) for op in OPS]
        values += [float(t.dtype == dtype) for dtype in DType]
        values += [float(t.layout == layout) for layout in Layout]
        values += [float(t.causal), float(t.masked), float(node.name == program.output)]
        for dim in range(6):
            size = t.shape[dim] if dim < len(t.shape) else 0
            axis = t.axes[dim].value if dim < len(t.axes) else ""
            values += [0.0 if size == "B" else signed_log(size), float(size == "B")]
            values += [float(axis == item) for item in AXES]
        for name in ATTRS:
            value = attrs.get(name)
            values += [
                float(isinstance(value, (float, int))),
                signed_log(value) if isinstance(value, (float, int)) else 0.0,
            ]
        # Shape-changing attributes are represented positionally, not by an arbitrary hash.
        for name in ("shape", "dims", "permutation", "padding", "axes", "order"):
            sequence = attrs.get(name, ())
            sequence = sequence if isinstance(sequence, tuple) else ()
            values += [
                signed_log(sequence[k])
                if k < len(sequence) and isinstance(sequence[k], int)
                else 0.0
                for k in range(6)
            ]
        param = next(
            (p for p in program.parameters if p.name == attrs.get("parameter")), None
        )
        values += [float(param is not None and param.init == item) for item in InitKind]
        values += [float(param is not None and param.trainable)]
        features.append(values)
        for port, source in enumerate(node.inputs):
            edges.append([index[source], i, min(port, 2)])
        if node.op is Op.STATE_READ:
            reads[str(attrs["slot"])].append(i)
        if node.op is Op.STATE_WRITE:
            writes[str(attrs["slot"])].append(i)
        if node.op is Op.PARAMETER:
            parameters[str(attrs["parameter"])].append(i)
    for slot in reads:
        edges += [[a, b, 3] for a in writes[slot] for b in reads[slot]]
    for aliases in parameters.values():
        edges += [[a, b, 4] for a in aliases for b in aliases if a != b]
    costs = v.cost.to_dict()
    summary = [signed_log(costs[k]) for k in sorted(costs) if isinstance(costs[k], int)]
    summary += [
        sum(node.op.value == op for node in nodes) / max(1, len(nodes)) for op in OPS
    ]
    return {
        "nodes": features,
        "edges": edges,
        "summary": summary,
        "costs": costs,
        "edge_types": list(EDGE_TYPES),
        "physical_node_count": len(nodes),
    }
