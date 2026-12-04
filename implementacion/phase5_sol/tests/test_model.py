from __future__ import annotations

import pytest
import torch
from torch.nn import functional

from neurodev_phase5sol.model import (
    CompatibilityRecycler,
    GeometryAwarePatternBranch,
    InterfaceSpec,
    ResidualPrototypeMemory,
    ThreeBranchPrimitiveOrganism,
    _adaptive_pool_weights,
    hard_compatibility_mask,
    token_coordinates,
)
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
)


def _interfaces() -> list[InterfaceSpec]:
    return [
        InterfaceSpec(
            "text",
            16,
            3,
            PrimitiveSource.LANGUAGE,
            PrimitiveLayout.SET,
        ),
        InterfaceSpec(
            "temporal",
            12,
            2,
            PrimitiveSource.TEMPORAL,
            PrimitiveLayout.SEQUENCE,
            channels=3,
            length=4,
        ),
        InterfaceSpec(
            "vision",
            16,
            4,
            PrimitiveSource.VISION,
            PrimitiveLayout.GRID,
            channels=1,
            height=4,
            width=4,
        ),
        InterfaceSpec(
            "control",
            6,
            2,
            PrimitiveSource.CONTROL,
            PrimitiveLayout.SET,
        ),
    ]


@pytest.mark.parametrize(("input_size", "output_size"), ((4, 8), (7, 3), (16, 4)))
def test_deterministic_pool_weights_match_adaptive_average_pooling(
    input_size: int, output_size: int
) -> None:
    values = torch.randn(2, 3, input_size)
    weights = _adaptive_pool_weights(input_size, output_size)
    observed = (values.unsqueeze(2) * weights[None, None, :, :]).sum(dim=-1)
    expected = functional.adaptive_avg_pool1d(values, output_size)
    assert torch.allclose(observed, expected, atol=1.0e-7, rtol=1.0e-6)


@pytest.mark.parametrize("index", range(4))
def test_geometry_aware_pattern_branches_are_exactly_neutral(index: int) -> None:
    spec = _interfaces()[index]
    branch = GeometryAwarePatternBranch(spec, tokens=8, dimension=48)
    output = branch(torch.randn(2, spec.input_features))
    assert output.shape == (2, 8, 48)
    assert torch.count_nonzero(output) == 0


@pytest.mark.parametrize("iterations", (1, 2, 4))
def test_recycler_shares_weights_and_is_initially_neutral(iterations: int) -> None:
    primitives = primitive_batch(
        torch.randn(2, 8, 48),
        role=PrimitiveRole.PHENOTYPE,
        layout=PrimitiveLayout.SEQUENCE,
        source_type=PrimitiveSource.TEMPORAL,
    )
    recycler = CompatibilityRecycler(48, 4, iterations)
    output = recycler(primitives)
    assert torch.equal(output.values, primitives.values)
    assert torch.count_nonzero(output.delta) == 0
    assert torch.count_nonzero(output.residual) == 0
    assert len(output.audit.iteration_delta_rms) == iterations
    assert len(output.audit.continuation_probability) == max(0, iterations - 1)
    assert all(
        0.0 <= float(probability.detach()) <= 1.0
        for probability in output.audit.continuation_probability
    )
    assert output.audit.algebra_blueprint_hash == recycler.algebra_blueprint_hash
    assert output.audit.algebra_blueprint_json == recycler.algebra_blueprint_json
    # Sólo existe un bloque qkv/output independientemente del número de iteraciones.
    assert sum(name.endswith("qkv.weight") for name, _ in recycler.named_parameters()) == 1


def test_adaptive_continuation_is_bounded_and_does_not_receive_interface_id() -> None:
    primitives = primitive_batch(
        torch.randn(3, 8, 48),
        role=PrimitiveRole.PHENOTYPE,
        layout=PrimitiveLayout.SEQUENCE,
        source_type=PrimitiveSource.TEMPORAL,
    )
    recycler = CompatibilityRecycler(48, 4, 2)
    with torch.no_grad():
        recycler.algebra.projections["residual_projection"].weight.fill_(0.02)
    output = recycler(primitives)
    assert len(output.audit.continuation_probability) == 1
    probability = float(output.audit.continuation_probability[0].detach())
    assert 0.0 < probability < 1.0
    architecture = recycler.architecture()
    assert architecture["first_iteration_always_active"] is True
    assert architecture["adaptive_bounded_continuation"] is True
    assert architecture["continuation_receives_interface_key"] is False


def test_adaptive_continuation_controller_receives_gradient() -> None:
    primitives = primitive_batch(
        torch.randn(2, 8, 48),
        role=PrimitiveRole.PHENOTYPE,
        layout=PrimitiveLayout.SET,
        source_type=PrimitiveSource.LANGUAGE,
    )
    recycler = CompatibilityRecycler(48, 4, 2)
    with torch.no_grad():
        recycler.algebra.projections["residual_projection"].weight.fill_(0.01)
    loss = recycler(primitives).values.square().mean()
    loss.backward()
    assert recycler.continue_controller.weight.grad is not None
    assert torch.count_nonzero(recycler.continue_controller.weight.grad) > 0


def test_recycler_update_really_passes_through_the_algebra_program() -> None:
    signature = TensorSignature(3, 48)
    replace_with_residual = AlgebraProgram(
        inputs={"base": signature, "residual": signature},
        nodes=(AlgebraNode("output", AlgebraOp.IDENTITY, ("residual",)),),
        outputs=("output",),
    )
    primitives = primitive_batch(
        torch.randn(1, 8, 48),
        role=PrimitiveRole.PHENOTYPE,
        layout=PrimitiveLayout.SET,
        source_type=PrimitiveSource.LANGUAGE,
    )
    recycler = CompatibilityRecycler(48, 4, 1, replace_with_residual)
    output = recycler(primitives)
    # Si la DSL se ejecuta, IDENTITY(residual) reemplaza el estado por el mensaje
    # atencional en vez de devolver silenciosamente el input.
    assert torch.count_nonzero(output.values) > 0
    assert not torch.equal(output.values, primitives.values)


def test_neutral_recycler_is_live_after_head_then_algebra_updates() -> None:
    torch.manual_seed(123)
    model = ThreeBranchPrimitiveOrganism([_interfaces()[0]], recycle_iterations=1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.2)
    inputs = torch.randn(6, 16)
    targets = torch.tensor([0, 1, 2, 0, 1, 2])

    # Primer update: la cabeza cero aprende, manteniendo el resto funcionalmente neutro.
    first = model("text", inputs)
    torch.nn.functional.cross_entropy(first.logits, targets).backward()
    head = model.heads["text"]
    assert isinstance(head, torch.nn.Linear)
    assert head.weight.grad is not None
    assert torch.count_nonzero(head.weight.grad) > 0
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    # Segundo backward: la cabeza ya transmite señal al único borde cero de la DSL.
    second = model("text", inputs)
    torch.nn.functional.cross_entropy(second.logits, targets).backward()
    projection = model.recycler.algebra.projections["residual_projection"]
    assert isinstance(projection, torch.nn.Linear)
    assert projection.weight.grad is not None
    assert torch.count_nonzero(projection.weight.grad) > 0
    optimizer.step()

    third = model("text", inputs)
    assert torch.count_nonzero(third.recycle_delta) > 0


def test_hard_compatibility_blocks_cross_modal_non_memory_pairs() -> None:
    language = primitive_batch(
        torch.randn(1, 2, 48),
        role=PrimitiveRole.PHENOTYPE,
        layout=PrimitiveLayout.SET,
        source_type=PrimitiveSource.LANGUAGE,
    )
    vision = primitive_batch(
        torch.randn(1, 2, 48),
        role=PrimitiveRole.PATTERN,
        layout=PrimitiveLayout.GRID,
        source_type=PrimitiveSource.VISION,
    )
    joined = PrimitiveBatch.concatenate((language, vision))
    mask = hard_compatibility_mask(joined)
    assert not bool(mask[:, :2, 2:].any())
    assert not bool(mask[:, 2:, :2].any())
    assert bool(mask[:, :2, :2].all())
    assert bool(mask[:, 2:, 2:].all())


def test_hard_compatibility_blocks_padding_in_both_directions() -> None:
    values = torch.randn(1, 2, 48)
    primitives = primitive_batch(
        values,
        role=PrimitiveRole.PHENOTYPE,
        layout=PrimitiveLayout.SET,
        source_type=PrimitiveSource.LANGUAGE,
        valid=torch.tensor([[True, False]]),
        reliability=torch.tensor([[[1.0], [0.0]]]),
    )
    mask = hard_compatibility_mask(primitives)
    assert bool(mask[0, 0, 0])
    assert not bool(mask[0, 1].any())
    assert not bool(mask[0, :, 1].any())


def test_sequence_coordinates_and_mask_are_strictly_causal() -> None:
    spec = _interfaces()[1]
    like = torch.zeros(1)
    coords = token_coordinates(spec, batch_size=2, tokens=4, like=like)
    assert coords.shape == (2, 4, 2)
    assert torch.allclose(coords[0, :, 0], torch.linspace(0.0, 1.0, 4))
    primitives = primitive_batch(
        torch.randn(1, 4, 48),
        role=PrimitiveRole.PHENOTYPE,
        layout=PrimitiveLayout.SEQUENCE,
        source_type=PrimitiveSource.TEMPORAL,
        coords=coords[:1],
    )
    mask = hard_compatibility_mask(primitives)[0]
    assert torch.equal(mask, torch.ones(4, 4, dtype=torch.bool).tril())


def test_grid_coordinates_follow_the_pattern_branch_two_by_four_layout() -> None:
    spec = _interfaces()[2]
    coords = token_coordinates(spec, batch_size=1, tokens=8, like=torch.zeros(1))
    assert coords.shape == (1, 8, 2)
    assert torch.equal(coords[0, :4, 1], torch.zeros(4))
    assert torch.equal(coords[0, 4:, 1], torch.ones(4))
    assert torch.allclose(coords[0, :4, 0], torch.linspace(0.0, 1.0, 4))


def test_residual_memory_is_fixed_bounded_and_never_writes_in_eval() -> None:
    memory = ResidualPrototypeMemory(capacity=8, dimension=48, ema_rate=0.2)
    residuals = torch.randn(12, 48)
    disabled = memory.write(residuals)
    assert disabled.reason == "DISABLED"
    assert memory.occupied == 0

    memory.eval()
    forbidden = memory.write(residuals, enabled=True)
    assert forbidden.reason == "EVAL_FORBIDDEN"
    assert memory.occupied == 0

    memory.train()
    written = memory.write(residuals, enabled=True)
    assert written.written == 12
    assert memory.slots.shape == (8, 48)
    assert memory.occupied == 8
    read = memory.read(torch.randn(3, 48))
    assert read.values.shape == (3, 48)
    assert read.weights.shape == (3, 8)
    assert torch.allclose(read.weights.sum(dim=-1), torch.ones(3))


def test_integrated_model_has_separable_groups_neutral_logits_and_audit() -> None:
    model = ThreeBranchPrimitiveOrganism(_interfaces(), recycle_iterations=2)
    output = model("vision", torch.randn(3, 16))
    assert output.logits.shape == (3, 4)
    assert output.pre_recycler_logits.shape == (3, 4)
    assert output.pattern_logits.shape == (3, 4)
    assert output.recycler_logits.shape == (3, 4)
    assert torch.count_nonzero(output.logits) == 0
    assert torch.count_nonzero(output.pre_recycler_logits) == 0
    assert torch.count_nonzero(output.pattern_logits) == 0
    assert torch.count_nonzero(output.recycler_logits) == 0
    assert torch.count_nonzero(output.patterns) == 0
    assert torch.count_nonzero(output.recycle_delta) == 0
    assert output.audit.memory_write.reason == "DISABLED"
    assert len(output.audit.recycler.iteration_delta_rms) == 2
    assert set(model.parameter_groups()) == {
        "phenotype",
        "patterns",
        "recycler",
        "homeostatic_gates",
    }
    assert all("family" not in name.lower() for name, _ in model.recycler.named_parameters())
    architecture = model.architecture()
    assert architecture["attention_receives_interface_key"] is False
    assert architecture["dual_pattern_auxiliary_heads"] is True
    assert architecture["auxiliary_heads_are_fresh_nonheritable"] is True
    assert architecture["recycler_fusion"] == (
        "PER_INTERFACE_GATED_RESIDUAL_LOGIT_CORRECTION"
    )
    recycler_architecture = architecture["recycler"]
    assert isinstance(recycler_architecture, dict)
    assert recycler_architecture["algebra_blueprint_hash"] == (
        output.audit.recycler.algebra_blueprint_hash
    )


def test_integrated_model_cannot_write_memory_during_inference() -> None:
    model = ThreeBranchPrimitiveOrganism(_interfaces())
    model.eval()
    output = model("control", torch.randn(2, 6), allow_memory_write=True)
    assert output.audit.memory_write.reason == "EVAL_FORBIDDEN"
    assert model.residual_memory.occupied == 0


def test_pre_recycler_logits_are_causally_independent_of_recycler_weights() -> None:
    torch.manual_seed(902)
    model = ThreeBranchPrimitiveOrganism([_interfaces()[1]], recycle_iterations=2)
    inputs = torch.randn(4, 12)
    before = model("temporal", inputs).pre_recycler_logits.detach().clone()
    with torch.no_grad():
        for parameter in model.recycler.parameters():
            parameter.add_(torch.randn_like(parameter) * 0.1)
        for parameter in model.residual_projection.parameters():
            parameter.add_(torch.randn_like(parameter) * 0.1)
    after = model("temporal", inputs).pre_recycler_logits.detach()
    assert torch.equal(before, after)


def test_correction_auxiliary_does_not_backpropagate_into_phenotype_or_pattern() -> None:
    torch.manual_seed(903)
    model = ThreeBranchPrimitiveOrganism([_interfaces()[0]], recycle_iterations=2)
    inputs = torch.randn(5, 16)
    targets = torch.tensor([0, 1, 2, 0, 1])
    output = model("text", inputs)
    loss = torch.nn.functional.cross_entropy(
        output.pre_recycler_logits.detach() + output.recycler_logits,
        targets,
    )
    loss.backward()
    protected = [
        *model.adapters.parameters(),
        *model.pattern_branches.parameters(),
        *model.heads.parameters(),
        *model.pattern_heads.parameters(),
    ]
    assert all(
        parameter.grad is None or torch.count_nonzero(parameter.grad) == 0
        for parameter in protected
    )
    recycler_gradients = [
        parameter.grad for parameter in model.recycler.parameters()
        if parameter.grad is not None
    ]
    assert recycler_gradients
    assert any(torch.count_nonzero(gradient) > 0 for gradient in recycler_gradients)
    assert all(head.bias is None for head in model.recycler_heads.values())


def test_realistic_six_interface_core_stays_below_the_declared_hard_cap() -> None:
    interfaces = [
        InterfaceSpec("text20", 4096, 20, PrimitiveSource.LANGUAGE, PrimitiveLayout.SET),
        InterfaceSpec(
            "har",
            1152,
            6,
            PrimitiveSource.TEMPORAL,
            PrimitiveLayout.SEQUENCE,
            channels=9,
            length=128,
        ),
        InterfaceSpec(
            "k49lt",
            784,
            49,
            PrimitiveSource.VISION,
            PrimitiveLayout.GRID,
            height=28,
            width=28,
        ),
        InterfaceSpec(
            "cifar100",
            3072,
            100,
            PrimitiveSource.VISION,
            PrimitiveLayout.GRID,
            channels=3,
            height=32,
            width=32,
        ),
        InterfaceSpec("cartpole", 4, 2, PrimitiveSource.CONTROL, PrimitiveLayout.SET),
        InterfaceSpec("acrobot", 6, 3, PrimitiveSource.CONTROL, PrimitiveLayout.SET),
    ]
    model = ThreeBranchPrimitiveOrganism(interfaces)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    assert parameters < 2_500_000


def test_external_pattern_hook_omits_fallback_parameters_and_keeps_fallback_api() -> None:
    spec = _interfaces()[0]
    external = ThreeBranchPrimitiveOrganism(
        [spec], external_pattern_interfaces={spec.key}
    )
    assert spec.key not in external.pattern_branches
    override = torch.randn(2, 8, 48)
    output = external(spec.key, torch.randn(2, 16), pattern_override=override)
    assert torch.equal(output.patterns, override)
    with pytest.raises(ValueError, match="requires pattern_override"):
        external(spec.key, torch.randn(2, 16))

    fallback = ThreeBranchPrimitiveOrganism([spec])
    assert fallback(spec.key, torch.randn(2, 16)).patterns.shape == (2, 8, 48)
