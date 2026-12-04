"""Reference skills expressed only through GALAXY.1 primitives."""

from __future__ import annotations

from dataclasses import replace
from enum import StrEnum

from neurodev_phase5sol.primitives import PrimitiveLayout
from neurodev_phase5sol1.contracts import SkillKind

from .dsl import CellNode, CellOp, GraphNode, GraphOp, ProgramSpec, ScanCellSpec, attrs


class ReferenceProgram(StrEnum):
    BOTTLENECK_RESIDUAL = "BOTTLENECK_RESIDUAL"
    CAUSAL_CONV1D = "CAUSAL_CONV1D"
    GRID_CONV2D = "GRID_CONV2D"
    GLOBAL_ATTENTION = "GLOBAL_ATTENTION"
    CAUSAL_ATTENTION = "CAUSAL_ATTENTION"
    GATED_SCAN = "GATED_SCAN"


def reference_program(kind: ReferenceProgram) -> ProgramSpec:
    if kind is ReferenceProgram.BOTTLENECK_RESIDUAL:
        return _residual()
    if kind is ReferenceProgram.CAUSAL_CONV1D:
        return _causal_conv()
    if kind is ReferenceProgram.GRID_CONV2D:
        return _grid_conv()
    if kind is ReferenceProgram.GLOBAL_ATTENTION:
        return _attention(PrimitiveLayout.SET, causal=False)
    if kind is ReferenceProgram.CAUSAL_ATTENTION:
        return _attention(PrimitiveLayout.SEQUENCE, causal=True)
    if kind is ReferenceProgram.GATED_SCAN:
        return _gated_scan()
    raise AssertionError(kind)


def native_skill(kind: ReferenceProgram) -> SkillKind:
    if kind is ReferenceProgram.GATED_SCAN:
        return SkillKind.GATED_MEMORY
    return SkillKind(kind.value)


def shuffled_program(program: ProgramSpec) -> ProgramSpec:
    """A valid equal-parameter topology perturbation, fixed before outcomes."""

    nodes = list(program.nodes)
    if "CONV" in program.name:
        shifts = [index for index, node in enumerate(nodes) if node.op is GraphOp.SHIFT]
        if shifts:
            selected = shifts[0]
            node = nodes[selected]
            if program.layout is PrimitiveLayout.SEQUENCE:
                nodes[selected] = replace(node, attrs=attrs(dt=0))
            else:
                nodes[selected] = replace(node, attrs=attrs(dx=0, dy=0))
    elif "ATTENTION" in program.name:
        aggregate = next(index for index, node in enumerate(nodes) if node.op is GraphOp.AGGREGATE)
        node = nodes[aggregate]
        query_name = next(item.name for item in nodes if item.name == "query")
        nodes[aggregate] = replace(node, inputs=(node.inputs[0], query_name))
    elif "RESIDUAL" in program.name:
        activation = next(index for index, node in enumerate(nodes) if node.op is GraphOp.GELU)
        nodes[activation] = replace(nodes[activation], op=GraphOp.TANH)
    elif "GATED_SCAN" in program.name:
        if program.cell is None:
            raise RuntimeError("gated scan lost cell")
        cell_nodes = list(program.cell.nodes)
        selected = next(index for index, node in enumerate(cell_nodes) if node.name == "candidate")
        cell_nodes[selected] = replace(cell_nodes[selected], op=CellOp.SIGMOID)
        return replace(
            program,
            name=f"{program.name}_SHUFFLED",
            cell=replace(program.cell, nodes=tuple(cell_nodes)),
        )
    return replace(program, name=f"{program.name}_SHUFFLED", nodes=tuple(nodes))


def _residual() -> ProgramSpec:
    return ProgramSpec(
        name="BOTTLENECK_RESIDUAL",
        layout=PrimitiveLayout.SET,
        nodes=(
            GraphNode("input", GraphOp.INPUT),
            GraphNode("norm", GraphOp.NORM, ("input",)),
            GraphNode("down", GraphOp.PROJECT, ("norm",), attrs(bias=True, out_width=12)),
            GraphNode("activation", GraphOp.GELU, ("down",)),
            GraphNode("output", GraphOp.PROJECT, ("activation",), attrs(bias=True, out_width=48)),
        ),
        output="output",
    )


def _causal_conv() -> ProgramSpec:
    nodes: list[GraphNode] = [GraphNode("input", GraphOp.INPUT), GraphNode("norm", GraphOp.NORM, ("input",))]
    projected: list[str] = []
    for index, dt in enumerate((-2, -1, 0)):
        shift = f"shift_{index}"
        project = f"project_{index}"
        nodes.append(GraphNode(shift, GraphOp.SHIFT, ("norm",), attrs(dt=dt)))
        nodes.append(
            GraphNode(
                project,
                GraphOp.PROJECT,
                (shift,),
                attrs(bias=index == 2, out_width=48),
            )
        )
        projected.append(project)
    nodes.append(GraphNode("sum_01", GraphOp.ADD, (projected[0], projected[1])))
    nodes.append(GraphNode("output", GraphOp.ADD, ("sum_01", projected[2])))
    return ProgramSpec(
        name="CAUSAL_CONV1D",
        layout=PrimitiveLayout.SEQUENCE,
        nodes=tuple(nodes),
        output="output",
    )


def _grid_conv() -> ProgramSpec:
    nodes: list[GraphNode] = [GraphNode("input", GraphOp.INPUT), GraphNode("norm", GraphOp.NORM, ("input",))]
    projected: list[str] = []
    offsets = tuple((dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1))
    for index, (dy, dx) in enumerate(offsets):
        shift = f"shift_{index}"
        project = f"project_{index}"
        nodes.append(GraphNode(shift, GraphOp.SHIFT, ("norm",), attrs(dx=dx, dy=dy)))
        nodes.append(
            GraphNode(
                project,
                GraphOp.PROJECT,
                (shift,),
                attrs(bias=index == len(offsets) - 1, out_width=48),
            )
        )
        projected.append(project)
    previous = projected[0]
    for index, name in enumerate(projected[1:], start=1):
        output = f"sum_{index}"
        nodes.append(GraphNode(output, GraphOp.ADD, (previous, name)))
        previous = output
    nodes.append(GraphNode("activation", GraphOp.GELU, (previous,)))
    nodes.append(GraphNode("output", GraphOp.PROJECT, ("activation",), attrs(bias=True, out_width=48)))
    return ProgramSpec(
        name="GRID_CONV2D",
        layout=PrimitiveLayout.GRID,
        nodes=tuple(nodes),
        output="output",
    )


def _attention(layout: PrimitiveLayout, *, causal: bool) -> ProgramSpec:
    name = "CAUSAL_ATTENTION" if causal else "GLOBAL_ATTENTION"
    mode = "CAUSAL" if causal else "FULL"
    return ProgramSpec(
        name=name,
        layout=layout,
        nodes=(
            GraphNode("input", GraphOp.INPUT),
            GraphNode("norm", GraphOp.NORM, ("input",)),
            GraphNode("query", GraphOp.PROJECT, ("norm",), attrs(bias=True, out_width=48)),
            GraphNode("key", GraphOp.PROJECT, ("norm",), attrs(bias=True, out_width=48)),
            GraphNode("value", GraphOp.PROJECT, ("norm",), attrs(bias=True, out_width=48)),
            GraphNode("scores", GraphOp.QK_SCORE, ("query", "key"), attrs(heads=4)),
            GraphNode("mask", GraphOp.MASK, ("scores",), attrs(mode=mode)),
            GraphNode("weights", GraphOp.SOFTMAX, ("mask",)),
            GraphNode("attended", GraphOp.AGGREGATE, ("weights", "value")),
            GraphNode("output", GraphOp.PROJECT, ("attended",), attrs(bias=True, out_width=48)),
        ),
        output="output",
    )


def _gated_scan() -> ProgramSpec:
    nodes: list[CellNode] = [
        CellNode("token", CellOp.INPUT_TOKEN),
        CellNode("state", CellOp.INPUT_STATE),
    ]
    for prefix in ("update", "candidate", "read", "proposal"):
        nodes.extend(
            (
                CellNode(f"{prefix}_x", CellOp.PROJECT, ("token",), attrs(bias=True, out_width=48)),
                CellNode(f"{prefix}_s", CellOp.PROJECT, ("state",), attrs(bias=False, out_width=48)),
                CellNode(f"{prefix}_pre", CellOp.ADD, (f"{prefix}_x", f"{prefix}_s")),
                CellNode(
                    prefix,
                    CellOp.SIGMOID if prefix in {"update", "read"} else CellOp.TANH,
                    (f"{prefix}_pre",),
                ),
            )
        )
    nodes.extend(
        (
            CellNode("retain_gate", CellOp.ONE_MINUS, ("update",)),
            CellNode("retained", CellOp.MULTIPLY, ("retain_gate", "state")),
            CellNode("written", CellOp.MULTIPLY, ("update", "candidate")),
            CellNode("updated", CellOp.ADD, ("retained", "written")),
            CellNode("read_updated", CellOp.MULTIPLY, ("read", "updated")),
            CellNode("not_read", CellOp.ONE_MINUS, ("read",)),
            CellNode("read_proposal", CellOp.MULTIPLY, ("not_read", "proposal")),
            CellNode("output", CellOp.ADD, ("read_updated", "read_proposal")),
        )
    )
    cell = ScanCellSpec(tuple(nodes), "output")
    return ProgramSpec(
        name="GATED_SCAN",
        layout=PrimitiveLayout.SEQUENCE,
        nodes=(
            GraphNode("input", GraphOp.INPUT),
            GraphNode("norm", GraphOp.NORM, ("input",)),
            GraphNode("pre", GraphOp.PROJECT, ("norm",), attrs(bias=True, out_width=48)),
            GraphNode("scan", GraphOp.SCAN, ("pre",)),
            GraphNode("output", GraphOp.PROJECT, ("scan",), attrs(bias=True, out_width=48)),
        ),
        output="output",
        cell=cell,
    )
