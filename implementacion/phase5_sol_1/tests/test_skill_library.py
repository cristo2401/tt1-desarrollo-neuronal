from __future__ import annotations

import dataclasses

import pytest
import torch
from neurodev_phase5sol.primitives import PrimitiveLayout

from neurodev_phase5sol1.contracts import EpisodicMemoryState, SkillKind
from neurodev_phase5sol1.skill_library import SkillLibrary


@pytest.mark.parametrize(
    ("layout", "expected"),
    [
        (
            PrimitiveLayout.SET,
            {
                SkillKind.IDENTITY,
                SkillKind.BOTTLENECK_RESIDUAL,
                SkillKind.GLOBAL_ATTENTION,
                SkillKind.GATED_MEMORY,
            },
        ),
        (
            PrimitiveLayout.SEQUENCE,
            {
                SkillKind.IDENTITY,
                SkillKind.BOTTLENECK_RESIDUAL,
                SkillKind.CAUSAL_CONV1D,
                SkillKind.GLOBAL_ATTENTION,
                SkillKind.CAUSAL_ATTENTION,
                SkillKind.GATED_MEMORY,
            },
        ),
        (
            PrimitiveLayout.GRID,
            {
                SkillKind.IDENTITY,
                SkillKind.BOTTLENECK_RESIDUAL,
                SkillKind.GRID_CONV2D,
                SkillKind.GLOBAL_ATTENTION,
                SkillKind.GATED_MEMORY,
            },
        ),
    ],
)
def test_resident_bank_is_fixed_shape_preserving_and_layout_safe(
    batch_factory, layout: PrimitiveLayout, expected: set[SkillKind]
) -> None:
    library = SkillLibrary()
    batch = batch_factory(layout)
    prototypes = torch.randn(8, 48)

    assert library.kinds == tuple(SkillKind)
    assert tuple(library.modules_by_kind) == tuple(kind.value for kind in SkillKind)
    assert set(library.compatible_kinds(batch)) == expected
    for kind in expected:
        result = library(kind, batch, prototypes)
        assert result.delta.shape == batch.values.shape
        assert torch.isfinite(result.delta).all()

    incompatible = set(SkillKind) - expected
    for kind in incompatible:
        with pytest.raises(ValueError, match="incompatible"):
            library(kind, batch, prototypes)


def test_identity_is_exact_value_conservation(batch_factory) -> None:
    library = SkillLibrary()
    batch = batch_factory(PrimitiveLayout.SEQUENCE)

    result = library(SkillKind.IDENTITY, batch)
    implanted = library.implant(SkillKind.IDENTITY, batch, gain=123.0)

    assert torch.equal(result.delta, torch.zeros_like(batch.values))
    assert torch.equal(implanted.values, batch.values)


@pytest.mark.parametrize(
    "kind",
    [
        SkillKind.CAUSAL_CONV1D,
        SkillKind.CAUSAL_ATTENTION,
        SkillKind.GATED_MEMORY,
    ],
)
def test_sequence_skills_have_no_future_value_or_gradient_leakage(
    batch_factory, kind: SkillKind
) -> None:
    torch.manual_seed(4)
    library = SkillLibrary()
    prototypes = torch.randn(8, 48)
    values = torch.randn(2, 8, 48, requires_grad=True)
    perturbed = values.detach().clone()
    perturbed[:, 5:] += 50.0
    original_batch = batch_factory(PrimitiveLayout.SEQUENCE, values=values)
    perturbed_batch = batch_factory(PrimitiveLayout.SEQUENCE, values=perturbed)

    original = library(kind, original_batch, prototypes).delta
    changed = library(kind, perturbed_batch, prototypes).delta
    assert torch.allclose(original[:, :5], changed[:, :5], atol=1e-6, rtol=1e-6)

    loss = original[:, 3].sum()
    gradient = torch.autograd.grad(loss, values)[0]
    assert torch.equal(gradient[:, 4:], torch.zeros_like(gradient[:, 4:]))


@pytest.mark.parametrize(
    "kind",
    [
        SkillKind.BOTTLENECK_RESIDUAL,
        SkillKind.CAUSAL_CONV1D,
        SkillKind.GLOBAL_ATTENTION,
        SkillKind.CAUSAL_ATTENTION,
        SkillKind.GATED_MEMORY,
    ],
)
def test_invalid_tokens_cannot_influence_valid_outputs(batch_factory, kind: SkillKind) -> None:
    torch.manual_seed(7)
    library = SkillLibrary()
    prototypes = torch.randn(8, 48)
    valid = torch.tensor([[True, True, True, True, True, False, False, False]])
    values = torch.randn(1, 8, 48)
    contaminated = values.clone()
    contaminated[:, 5:] = 1e6
    clean_batch = batch_factory(PrimitiveLayout.SEQUENCE, values=values, valid=valid)
    contaminated_batch = batch_factory(PrimitiveLayout.SEQUENCE, values=contaminated, valid=valid)

    clean = library(kind, clean_batch, prototypes).delta
    dirty = library(kind, contaminated_batch, prototypes).delta

    assert torch.allclose(clean[:, :5], dirty[:, :5], atol=1e-6, rtol=1e-6)
    assert torch.count_nonzero(dirty[:, 5:]) == 0


def test_grid_convolution_respects_missing_cells(batch_factory) -> None:
    torch.manual_seed(9)
    library = SkillLibrary()
    valid = torch.tensor([[True, True, False, True, True, False, True, True]])
    values = torch.randn(1, 8, 48)
    contaminated = values.clone()
    contaminated[:, ~valid[0]] = -1e6
    clean_batch = batch_factory(PrimitiveLayout.GRID, values=values, valid=valid)
    contaminated_batch = batch_factory(PrimitiveLayout.GRID, values=contaminated, valid=valid)

    clean = library(SkillKind.GRID_CONV2D, clean_batch).delta
    dirty = library(SkillKind.GRID_CONV2D, contaminated_batch).delta

    assert torch.allclose(clean[:, valid[0]], dirty[:, valid[0]], atol=1e-6, rtol=1e-6)
    assert torch.count_nonzero(dirty[:, ~valid[0]]) == 0


@pytest.mark.parametrize("kind", [SkillKind.GLOBAL_ATTENTION, SkillKind.GATED_MEMORY])
def test_set_skills_are_permutation_equivariant(batch_factory, kind: SkillKind) -> None:
    torch.manual_seed(11)
    library = SkillLibrary()
    prototypes = torch.randn(8, 48)
    values = torch.randn(2, 8, 48)
    valid = torch.tensor(
        [
            [True, True, True, False, True, True, False, True],
            [True, False, True, True, True, False, True, True],
        ]
    )
    permutation = torch.tensor([6, 1, 4, 0, 7, 3, 5, 2])
    batch = batch_factory(PrimitiveLayout.SET, values=values, valid=valid)
    permuted = batch_factory(
        PrimitiveLayout.SET,
        values=values[:, permutation],
        valid=valid[:, permutation],
    )

    expected = library(kind, batch, prototypes).delta[:, permutation]
    observed = library(kind, permuted, prototypes).delta
    assert torch.allclose(expected, observed, atol=1e-6, rtol=1e-6)


def test_gated_memory_is_explicit_resettable_and_not_persistent(batch_factory) -> None:
    torch.manual_seed(17)
    library = SkillLibrary()
    prototypes = torch.randn(8, 48, requires_grad=True)
    first = batch_factory(PrimitiveLayout.SEQUENCE)
    zeros = batch_factory(PrimitiveLayout.SEQUENCE, values=torch.zeros(2, 8, 48))

    first_result = library(SkillKind.GATED_MEMORY, first, prototypes)
    assert first_result.next_memory is not None
    carried = library(SkillKind.GATED_MEMORY, zeros, prototypes, first_result.next_memory)
    reset = library(
        SkillKind.GATED_MEMORY,
        zeros,
        prototypes,
        first_result.next_memory.reset(),
    )
    stateless = library(SkillKind.GATED_MEMORY, zeros, prototypes)

    assert not torch.allclose(carried.delta, reset.delta)
    assert torch.equal(reset.delta, stateless.delta)
    assert torch.equal(
        library(SkillKind.GATED_MEMORY, first, prototypes).delta,
        first_result.delta,
    )
    first_result.delta.square().mean().backward()
    assert prototypes.grad is not None
    assert torch.count_nonzero(prototypes.grad) > 0


def test_memory_state_rejects_wrong_batch(batch_factory) -> None:
    library = SkillLibrary()
    batch = batch_factory(PrimitiveLayout.SEQUENCE, batch_size=2)
    wrong = EpisodicMemoryState(torch.zeros(1, 48))
    with pytest.raises(ValueError, match="match"):
        library(SkillKind.GATED_MEMORY, batch, torch.randn(8, 48), wrong)


def test_compatibility_query_fails_closed_on_malformed_metadata(batch_factory) -> None:
    library = SkillLibrary()
    batch = batch_factory(PrimitiveLayout.SET)
    bad_coords = batch.coords.clone()
    bad_coords[:, :, 0] = torch.linspace(0.0, 1.0, 8)

    with pytest.raises(ValueError, match="canonical"):
        library.compatible_kinds(dataclasses.replace(batch, coords=bad_coords))


def test_memory_state_is_rejected_by_stateless_skills(batch_factory) -> None:
    library = SkillLibrary()
    batch = batch_factory(PrimitiveLayout.SEQUENCE)
    memory = EpisodicMemoryState.zeros(batch.batch_size, like=batch.values)

    with pytest.raises(ValueError, match="only"):
        library(SkillKind.CAUSAL_ATTENTION, batch, memory_state=memory)
