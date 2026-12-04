from __future__ import annotations

from dataclasses import replace

import pytest

from neurodev_galaxy1.r2.canonical import verify_normalization_certificate
from neurodev_galaxy1.r2.eqsat import evaluate_equality_saturation, verify_equality_audit
from neurodev_galaxy1.r2.ir import (
    Axis,
    DType,
    InitKind,
    Layout,
    Node,
    Op,
    ParameterSpec,
    Program,
    TensorType,
    attrs,
)
from neurodev_galaxy1.r2.macros import MacroDefinition, MacroRegistry
from neurodev_galaxy1.r2.verify import ProgramBudget, verify_program

from .helpers import carrier, state_transition_program, zero_branch_program


def test_alpha_renaming_and_topological_order_have_one_hash() -> None:
    first = verify_program(zero_branch_program())
    second = verify_program(zero_branch_program(renamed=True))
    assert first.program_sha256 == second.program_sha256
    assert first.canonical.canonical_json == second.canonical.canonical_json


def test_exact_identity_rewrite_is_certified_and_replayable() -> None:
    direct = verify_program(zero_branch_program())
    redundant = verify_program(zero_branch_program(with_identity=True))
    assert direct.program_sha256 == redundant.program_sha256
    certificate = redundant.canonical.normalization
    assert any(item.rule == "IDENTITY_ELIMINATION" for item in certificate.steps)
    assert (
        verify_normalization_certificate(
            redundant.canonical.program, redundant.canonical.normalization
        )
        is False
    )
    # The certificate is bound to the expanded pre-canonical source, not an arbitrary program.
    assert verify_normalization_certificate(zero_branch_program(with_identity=True), certificate)


def test_bounded_egraph_is_deterministic_and_rejects_mutated_audit() -> None:
    verified = verify_program(zero_branch_program(with_identity=True))
    audit = evaluate_equality_saturation(verified)
    assert audit.saturated
    assert verify_equality_audit(verified, audit)
    assert not verify_equality_audit(verified, replace(audit, semantic_sha256="0" * 64))


def test_macro_and_manual_expansion_share_physical_hash() -> None:
    down = ParameterSpec(
        "down",
        TensorType(DType.FLOAT32, (48, 12), (Axis.CHANNEL, Axis.FEATURE)),
    )
    up = ParameterSpec(
        "up",
        TensorType(DType.FLOAT32, (12, 48), (Axis.FEATURE, Axis.CHANNEL)),
        init=InitKind.ZERO,
    )
    macro = MacroDefinition(
        "anonymous_transform",
        1,
        (
            Node("p0", Op.PARAMETER, attrs=attrs(parameter="down")),
            Node("h", Op.MATMUL, ("arg.0", "p0")),
            Node("a", Op.GELU, ("h",)),
            Node("p1", Op.PARAMETER, attrs=attrs(parameter="up")),
            Node("d", Op.MATMUL, ("a", "p1")),
            Node("y", Op.ADD, ("arg.0", "d")),
        ),
        "y",
        (down, up),
    )
    source = Program(
        "macro_source",
        Layout.SEQUENCE,
        carrier(Layout.SEQUENCE),
        (
            Node("x", Op.INPUT),
            Node("call", Op.CALL, ("x",), attrs=attrs(macro="anonymous_transform")),
        ),
        "call",
    )
    macro_verified = verify_program(source, registry=MacroRegistry((macro,)))
    manual = verify_program(zero_branch_program())
    assert macro_verified.program_sha256 == manual.program_sha256
    assert macro_verified.expansion.calls_expanded == 1


def test_state_effects_are_explicit_and_budgeted() -> None:
    verified = verify_program(state_transition_program())
    effects = dict(verified.node_effects)
    assert sum(bool(item.state_reads) for item in effects.values()) == 1
    assert sum(bool(item.state_writes) for item in effects.values()) == 1
    assert verified.cost.persistent_state_bytes_per_example == 48 * 4


def test_invalid_graphs_fail_closed() -> None:
    program = zero_branch_program()
    cyclic = replace(
        program,
        nodes=(Node("a", Op.IDENTITY, ("b",)), Node("b", Op.IDENTITY, ("a",))),
        output="a",
        parameters=(),
    )
    with pytest.raises(ValueError, match="cycle"):
        verify_program(cyclic)
    with pytest.raises(ValueError, match="node budget"):
        verify_program(program, budget=ProgramBudget(maximum_nodes=2))


def test_noncanonical_external_abi_is_rejected() -> None:
    source = zero_branch_program()
    wrong_type = TensorType(
        DType.FLOAT32,
        ("B", 8, 48),
        (Axis.BATCH, Axis.TOKEN, Axis.CHANNEL),
        layout=Layout.SEQUENCE,
        causal=False,
        masked=True,
    )
    with pytest.raises(ValueError, match="external input"):
        verify_program(replace(source, input_type=wrong_type))
