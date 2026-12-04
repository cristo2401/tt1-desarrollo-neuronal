from __future__ import annotations

import dataclasses
import json

import pytest
import torch
from neurodev_phase5sol.primitives import (
    PrimitiveLayout,
    PrimitiveRole,
    PrimitiveSource,
    primitive_batch,
)

from neurodev_phase5sol1.contracts import (
    MODEL_DIMENSION,
    TOKEN_COUNT,
    EpisodicMemoryState,
    SkillABI,
    SkillKind,
    batch_layout,
    validate_primitive_batch,
)


def test_reference_abi_round_trip_and_hash_are_stable() -> None:
    abi = SkillABI.reference()
    restored = SkillABI.from_dict(json.loads(abi.canonical_json()))

    assert restored == abi
    assert restored.sha256() == abi.sha256()
    assert len(abi.sha256()) == 64
    assert tuple(descriptor.kind for descriptor in abi.descriptors) == tuple(SkillKind)


def test_abi_rejects_unknown_fields_and_modified_semantics() -> None:
    payload = SkillABI.reference().to_dict()
    payload["unknown"] = True
    with pytest.raises(ValueError, match="keys mismatch"):
        SkillABI.from_dict(payload)

    payload = SkillABI.reference().to_dict()
    descriptors = payload["descriptors"]
    assert isinstance(descriptors, list)
    first = descriptors[0]
    assert isinstance(first, dict)
    first["causal"] = False
    with pytest.raises(ValueError, match="immutable"):
        SkillABI.from_dict(payload)

    payload = SkillABI.reference().to_dict()
    payload["attention_heads"] = 8
    with pytest.raises(ValueError, match="four heads"):
        SkillABI.from_dict(payload)


def test_serialized_abi_contains_no_environment_identifiers() -> None:
    encoded = SkillABI.reference().canonical_json().casefold()
    for forbidden in ("dataset", "task", "family", "interface", "sample"):
        assert forbidden not in encoded


def test_set_coordinates_are_order_free_and_sequence_is_ordered(batch_factory) -> None:
    set_batch = batch_factory(PrimitiveLayout.SET)
    sequence_batch = batch_factory(PrimitiveLayout.SEQUENCE)

    assert torch.count_nonzero(set_batch.coords) == 0
    assert torch.equal(sequence_batch.coords[0, :, 1], torch.zeros(TOKEN_COUNT))
    assert torch.all(sequence_batch.coords[0, 1:, 0] > sequence_batch.coords[0, :-1, 0])
    assert batch_layout(set_batch) is PrimitiveLayout.SET


def test_contract_rejects_wrong_shape_role_layout_and_coordinates(batch_factory) -> None:
    wrong_shape = primitive_batch(
        torch.randn(2, TOKEN_COUNT - 1, MODEL_DIMENSION),
        role=PrimitiveRole.PHENOTYPE,
        layout=PrimitiveLayout.SEQUENCE,
        source_type=PrimitiveSource.TEMPORAL,
    )
    with pytest.raises(ValueError, match="shape"):
        validate_primitive_batch(wrong_shape)

    batch = batch_factory(PrimitiveLayout.SEQUENCE)
    wrong_role = dataclasses.replace(
        batch, role=torch.full_like(batch.role, int(PrimitiveRole.PATTERN))
    )
    with pytest.raises(ValueError, match="PHENOTYPE"):
        validate_primitive_batch(wrong_role)

    mixed_layout = batch.layout.clone()
    mixed_layout[0, -1] = int(PrimitiveLayout.GRID)
    with pytest.raises(ValueError, match="mix"):
        validate_primitive_batch(dataclasses.replace(batch, layout=mixed_layout))

    bad_coords = batch.coords.clone()
    bad_coords[0, 0, 0] = 0.5
    with pytest.raises(ValueError, match="canonical"):
        validate_primitive_batch(dataclasses.replace(batch, coords=bad_coords))


def test_ephemeral_memory_is_explicit_detachable_and_resettable() -> None:
    source = torch.randn(3, MODEL_DIMENSION, requires_grad=True)
    memory = EpisodicMemoryState(source)

    assert memory.values.requires_grad
    assert not memory.detached().values.requires_grad
    assert torch.equal(memory.reset().values, torch.zeros_like(source))
