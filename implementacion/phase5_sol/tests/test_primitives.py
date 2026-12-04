from __future__ import annotations

from dataclasses import fields

import pytest
import torch

from neurodev_phase5sol.primitives import (
    AlgebraNode,
    AlgebraOp,
    AlgebraProgram,
    PrimitiveBatch,
    PrimitiveLayout,
    PrimitiveRole,
    PrimitiveSource,
    TensorSignature,
    primitive_batch,
    reference_gated_residual_program,
)


def test_primitive_batch_is_strict_and_has_no_family_identity() -> None:
    values = torch.arange(2 * 3 * 4, dtype=torch.float32).reshape(2, 3, 4)
    batch = primitive_batch(
        values,
        role=PrimitiveRole.PHENOTYPE,
        layout=PrimitiveLayout.SEQUENCE,
        source_type=PrimitiveSource.TEMPORAL,
    )
    assert batch.masked_mean().shape == (2, 4)
    assert batch.dimension == 4
    assert {item.name for item in fields(PrimitiveBatch)} == {
        "values",
        "valid",
        "role",
        "layout",
        "coords",
        "source_type",
        "reliability",
    }

    with pytest.raises(ValueError, match="zero reliability"):
        PrimitiveBatch(
            values,
            torch.tensor([[True, True, False], [True, True, True]]),
            batch.role,
            batch.layout,
            batch.coords,
            batch.source_type,
            torch.ones(2, 3, 1),
        )


def test_primitive_concatenation_preserves_typed_metadata() -> None:
    left = primitive_batch(
        torch.ones(2, 3, 4),
        role=PrimitiveRole.PHENOTYPE,
        layout=PrimitiveLayout.SET,
        source_type=PrimitiveSource.LANGUAGE,
    )
    right = primitive_batch(
        torch.zeros(2, 2, 4),
        role=PrimitiveRole.PATTERN,
        layout=PrimitiveLayout.SET,
        source_type=PrimitiveSource.LANGUAGE,
    )
    joined = PrimitiveBatch.concatenate((left, right))
    assert joined.values.shape == (2, 5, 4)
    assert torch.equal(joined.role[:, :3], torch.full((2, 3), int(PrimitiveRole.PHENOTYPE)))
    assert torch.equal(joined.role[:, 3:], torch.full((2, 2), int(PrimitiveRole.PATTERN)))


def test_reference_algebra_is_neutral_and_stably_serializable() -> None:
    program = reference_gated_residual_program(6)
    assert AlgebraProgram.from_json(program.to_json()).to_json() == program.to_json()
    compiled = program.compile()
    base = torch.randn(2, 3, 6)
    residual = torch.randn(2, 3, 6)
    output = compiled({"base": base, "residual": residual})["output"]
    assert torch.equal(output, base)
    assert program.parameter_count == 6 * 6 + 6 + 1


def test_algebra_executes_all_bounded_ops() -> None:
    signature = TensorSignature(3, 4)
    program = AlgebraProgram(
        inputs={"x": signature, "y": signature},
        nodes=(
            AlgebraNode("identity", AlgebraOp.IDENTITY, ("x",)),
            AlgebraNode("sum", AlgebraOp.ADD, ("identity", "y")),
            AlgebraNode("product", AlgebraOp.MULTIPLY, ("sum", "y")),
            AlgebraNode("sigmoid", AlgebraOp.SIGMOID, ("product",)),
            AlgebraNode("tanh", AlgebraOp.TANH, ("sigmoid",)),
            AlgebraNode("softmax", AlgebraOp.SOFTMAX, ("tanh",), axis=-1),
            AlgebraNode("normalized", AlgebraOp.NORM, ("softmax",)),
            AlgebraNode("output", AlgebraOp.GATED_ADD, ("normalized", "x")),
        ),
        outputs=("output",),
    )
    output = program.compile()({"x": torch.ones(2, 3, 4), "y": torch.ones(2, 3, 4)})
    assert output["output"].shape == (2, 3, 4)
    assert torch.isfinite(output["output"]).all()
    with pytest.raises(ValueError, match="runtime shapes"):
        program.compile()(
            {"x": torch.ones(2, 3, 4), "y": torch.ones(1, 3, 4)}
        )


def test_algebra_rejects_cycles_type_errors_and_budget_excess() -> None:
    signature = TensorSignature(3, 4)
    with pytest.raises(ValueError, match="cycle"):
        AlgebraProgram(
            inputs={"x": signature},
            nodes=(
                AlgebraNode("a", AlgebraOp.IDENTITY, ("b",)),
                AlgebraNode("b", AlgebraOp.IDENTITY, ("a",)),
            ),
            outputs=("a",),
        )
    with pytest.raises(ValueError, match="identical tensor signatures"):
        AlgebraProgram(
            inputs={"x": signature},
            nodes=(
                AlgebraNode("wide", AlgebraOp.PROJECT, ("x",), output_dimension=5),
                AlgebraNode("bad", AlgebraOp.ADD, ("x", "wide")),
            ),
            outputs=("bad",),
        )
    with pytest.raises(ValueError, match="parameter budget"):
        AlgebraProgram(
            inputs={"x": signature},
            nodes=(AlgebraNode("wide", AlgebraOp.PROJECT, ("x",), output_dimension=8),),
            outputs=("wide",),
            max_parameters=1,
        )
