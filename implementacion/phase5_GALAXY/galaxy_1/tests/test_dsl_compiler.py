from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from neurodev_phase5sol.primitives import (
    PrimitiveLayout,
    PrimitiveRole,
    PrimitiveSource,
    primitive_batch,
)
from neurodev_phase5sol1.contracts import canonical_coords

from neurodev_galaxy1.compiler import CompiledProgram
from neurodev_galaxy1.dsl import GraphNode, GraphOp, ProgramBudget, ProgramSpec, attrs
from neurodev_galaxy1.templates import ReferenceProgram, reference_program


def _batch(layout: PrimitiveLayout, batch_size: int = 3) -> object:
    values = torch.randn(batch_size, 8, 48)
    return primitive_batch(
        values,
        role=PrimitiveRole.PHENOTYPE,
        layout=layout,
        source_type=PrimitiveSource.TEMPORAL,
        coords=canonical_coords(layout, batch_size, like=values),
    )


@pytest.mark.parametrize("kind", tuple(ReferenceProgram))
def test_reference_programs_roundtrip_compile_and_backprop(kind: ReferenceProgram) -> None:
    spec = reference_program(kind)
    audit = spec.validate()
    restored = ProgramSpec.from_json(spec.canonical_json().replace('{', '{"name":"restored",', 1))
    # canonical_json intentionally omits the non-structural display name; normal serialization does not.
    restored = ProgramSpec.from_dict(spec.to_dict())
    assert restored.sha256() == spec.sha256()
    compiled = CompiledProgram(restored)
    batch = _batch(spec.layout)
    output = compiled(batch)  # type: ignore[arg-type]
    assert output.shape == (3, 8, 48)
    assert audit.parameter_count == sum(parameter.numel() for parameter in compiled.parameters())
    output.square().mean().backward()
    assert any(parameter.grad is not None for parameter in compiled.parameters())


def test_commutative_hash_ignores_input_order_and_display_name() -> None:
    base = ProgramSpec(
        name="left",
        layout=PrimitiveLayout.SET,
        nodes=(
            GraphNode("input", GraphOp.INPUT),
            GraphNode("a", GraphOp.PROJECT, ("input",), attrs(bias=True, out_width=48)),
            GraphNode("b", GraphOp.PROJECT, ("input",), attrs(bias=True, out_width=48)),
            GraphNode("output", GraphOp.ADD, ("a", "b")),
        ),
        output="output",
    )
    swapped_nodes = list(base.nodes)
    swapped_nodes[-1] = replace(swapped_nodes[-1], inputs=("b", "a"))
    swapped = replace(base, name="right", nodes=tuple(swapped_nodes))
    assert base.validate().program_sha256 == swapped.validate().program_sha256


def test_unsafe_attention_and_future_shift_fail_closed() -> None:
    attention = reference_program(ReferenceProgram.CAUSAL_ATTENTION)
    nodes = list(attention.nodes)
    mask = next(index for index, node in enumerate(nodes) if node.op is GraphOp.MASK)
    nodes[mask] = replace(nodes[mask], attrs=attrs(mode="FULL"))
    with pytest.raises(ValueError, match="requires CAUSAL"):
        replace(attention, nodes=tuple(nodes)).validate()
    conv = reference_program(ReferenceProgram.CAUSAL_CONV1D)
    nodes = list(conv.nodes)
    shift = next(index for index, node in enumerate(nodes) if node.op is GraphOp.SHIFT)
    nodes[shift] = replace(nodes[shift], attrs=attrs(dt=1))
    with pytest.raises(ValueError, match="causal"):
        replace(conv, nodes=tuple(nodes)).validate()


def test_budget_rejects_before_parameter_allocation() -> None:
    program = reference_program(ReferenceProgram.GRID_CONV2D)
    with pytest.raises(ValueError, match="parameter budget"):
        CompiledProgram(program, ProgramBudget(maximum_parameters=100))
