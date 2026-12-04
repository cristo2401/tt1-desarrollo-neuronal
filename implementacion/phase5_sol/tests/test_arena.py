from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from torch import Tensor
from torch.utils.data import DataLoader

from neurodev_phase5sol.arena import (
    ArenaCorruptionError,
    ArenaSplit,
    PrimitiveArena,
    PrimitiveArenaDataset,
    ValueKind,
)
from neurodev_phase5sol.primitives import AlgebraOp


def _small_arena() -> PrimitiveArena:
    return PrimitiveArena(samples_per_program=12)


def test_arena_is_deterministic_and_dataloader_ready() -> None:
    first = _small_arena()
    second = _small_arena()
    first_data = first.dataset(ArenaSplit.TRAIN_DISCOVERY)
    second_data = second.dataset(ArenaSplit.TRAIN_DISCOVERY)
    assert first.arena_spec_hash == second.arena_spec_hash
    assert first_data.dataset_spec_hash == second_data.dataset_spec_hash
    assert len(first_data) == len(second_data)
    for index in (0, len(first_data) // 2, len(first_data) - 1):
        left = first_data[index]
        right = second_data[index]
        assert left.keys() == right.keys()
        assert all(torch.equal(left[name], right[name]) for name in left)
        assert first_data.metadata(index) == second_data.metadata(index)

    batch = next(iter(DataLoader(first_data, batch_size=7, shuffle=False)))
    assert isinstance(batch, dict)
    tensors = {name: value for name, value in batch.items() if isinstance(value, Tensor)}
    assert tensors["data"].shape[0] == 7
    assert tensors["instructions"].shape[0] == 7
    assert tensors["target"].shape == (7,)


@pytest.mark.parametrize("split", tuple(ArenaSplit))
def test_every_split_and_program_is_exactly_balanced(split: ArenaSplit) -> None:
    dataset = _small_arena().dataset(split)
    assert dataset.class_counts[0] == dataset.class_counts[1]
    assert all(counts == {0: 6, 1: 6} for counts in dataset.program_class_counts.values())
    assert dataset.audit_integrity()["all_samples_valid"] is True


def test_splits_have_zero_graph_overlap_and_are_not_example_partitions() -> None:
    arena = _small_arena()
    audit = arena.audit()
    assert audit.zero_graph_overlap
    assert all(not overlap for overlap in audit.pairwise_graph_overlap.values())
    assert audit.held_out_depth_strictly_deeper
    assert audit.held_out_composition_within_discovery_depth
    assert not audit.confirmatory_test_created

    graph_sets = [set(values) for values in audit.split_graph_hashes.values()]
    assert sum(len(values) for values in graph_sets) == len(set().union(*graph_sets))
    assert all(len(values) > 1 for values in graph_sets)


def test_depth_holdout_is_strict_and_composition_reuses_only_primitives() -> None:
    arena = _small_arena()
    audit = arena.audit()
    discovery = audit.depth_ranges[ArenaSplit.TRAIN_DISCOVERY.value]
    composition = audit.depth_ranges[ArenaSplit.HELD_OUT_COMPOSITION.value]
    held_depth = audit.depth_ranges[ArenaSplit.HELD_OUT_DEPTH.value]
    assert composition[1] <= discovery[1] < held_depth[0]

    discovery_blueprints = arena.dataset(ArenaSplit.TRAIN_DISCOVERY).blueprints
    held_blueprints = (
        *arena.dataset(ArenaSplit.HELD_OUT_COMPOSITION).blueprints,
        *arena.dataset(ArenaSplit.HELD_OUT_DEPTH).blueprints,
    )
    discovery_ops = {node.op for blueprint in discovery_blueprints for node in blueprint.nodes}
    held_ops = {node.op for blueprint in held_blueprints for node in blueprint.nodes}
    assert discovery_ops == held_ops == {
        AlgebraOp.ADD,
        AlgebraOp.MULTIPLY,
        AlgebraOp.SIGMOID,
        AlgebraOp.TANH,
    }
    kinds = {kind for blueprint in arena.blueprints for kind in blueprint.input_kinds}
    assert kinds == {ValueKind.SCALAR, ValueKind.VECTOR}


def test_instruction_input_is_structural_and_contains_no_opaque_program_id() -> None:
    arena = _small_arena()
    dataset = arena.dataset(ArenaSplit.HELD_OUT_COMPOSITION)
    sample = dataset[0]
    assert set(sample) == {
        "data",
        "data_mask",
        "data_kind",
        "instructions",
        "instruction_mask",
        "target",
    }
    schema = arena.instruction_schema
    assert schema.to_dict()["contains_opaque_program_id"] is False
    active = sample["instructions"][sample["instruction_mask"]]
    op_one_hot = active[:, : schema.kind_offset]
    kind_one_hot = active[:, schema.kind_offset : schema.kind_offset + 2]
    assert torch.equal(op_one_hot.sum(dim=1), torch.ones(len(active)))
    assert torch.equal(kind_one_hot.sum(dim=1), torch.ones(len(active)))
    assert dataset.metadata(0).blueprint.graph_hash == dataset.metadata(0).graph_hash


def test_sample_and_blueprint_corruption_are_detected() -> None:
    arena = _small_arena()
    dataset = arena.dataset(ArenaSplit.TRAIN_DISCOVERY)
    clean = dataset[0]
    dataset.validate_sample(0, clean)

    corrupted_target = _clone_sample(clean)
    corrupted_target["target"] = 1 - corrupted_target["target"]
    with pytest.raises(ArenaCorruptionError, match="target"):
        dataset.validate_sample(0, corrupted_target)

    corrupted_instruction = _clone_sample(clean)
    corrupted_instruction["instructions"][0, 0] = 0.0
    with pytest.raises(ArenaCorruptionError, match="instruction"):
        dataset.validate_sample(0, corrupted_instruction)

    blueprint = dataset.metadata(0).blueprint
    corrupted_blueprint = replace(blueprint, graph_hash="0" * 64)
    with pytest.raises(ArenaCorruptionError, match="blueprint"):
        arena.validate_blueprint(corrupted_blueprint)


def test_specs_hash_blueprints_and_manifests_are_self_consistent() -> None:
    arena = _small_arena()
    hashes: set[str] = set()
    for split in ArenaSplit:
        dataset: PrimitiveArenaDataset = arena.dataset(split)
        manifest = dataset.manifest()
        assert manifest["arena_spec_hash"] == arena.arena_spec_hash
        assert manifest["dataset_spec_hash"] == dataset.dataset_spec_hash
        assert manifest["confirmatory_test"] is False
        for blueprint in dataset.blueprints:
            arena.validate_blueprint(blueprint)
            assert len(blueprint.graph_hash) == 64
            assert len(blueprint.program_spec_hash) == 64
            hashes.add(blueprint.program_spec_hash)
    assert len(hashes) == len(arena.blueprints)


def _clone_sample(sample: dict[str, Tensor]) -> dict[str, Tensor]:
    return {name: value.clone() for name, value in sample.items()}
