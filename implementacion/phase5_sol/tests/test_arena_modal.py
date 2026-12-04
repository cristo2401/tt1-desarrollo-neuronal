from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from torch import Tensor
from torch.utils.data import DataLoader

from neurodev_phase5sol.arena import ArenaSplit
from neurodev_phase5sol.arena_modal import (
    ModalArenaCorruptionError,
    ModalArenaDataset,
    ModalFamily,
    ModalPrimitiveArena,
)
from neurodev_phase5sol.model import GeometryAwarePatternBranch
from neurodev_phase5sol.primitives import PrimitiveLayout, PrimitiveSource


def _small_arena() -> ModalPrimitiveArena:
    return ModalPrimitiveArena(pairs_per_template=3)


@pytest.mark.parametrize("family", tuple(ModalFamily))
@pytest.mark.parametrize("split", tuple(ArenaSplit))
def test_modal_datasets_are_deterministic_balanced_and_dataloader_ready(
    family: ModalFamily,
    split: ArenaSplit,
) -> None:
    first_arena = _small_arena()
    second_arena = _small_arena()
    first = first_arena.dataset(family, split)
    second = second_arena.dataset(family, split)
    assert first.dataset_spec_hash == second.dataset_spec_hash
    assert len(first) == len(second)
    assert first.class_counts == {
        0: len(first.templates) * first.pairs_per_template,
        1: len(first.templates) * first.pairs_per_template,
    }
    assert all(
        counts == {0: first.pairs_per_template, 1: first.pairs_per_template}
        for counts in first.template_class_counts.values()
    )
    for index in (0, len(first) // 2, len(first) - 1):
        left = first[index]
        right = second[index]
        assert left.keys() == right.keys() == {"inputs", "target"}
        assert all(torch.equal(left[name], right[name]) for name in left)
        assert first.metadata(index) == second.metadata(index)

    batch = next(iter(DataLoader(first, batch_size=5, shuffle=False)))
    assert batch["inputs"].shape == (5, first.interface_spec.input_features)
    assert batch["target"].shape == (5,)


def test_generation_seed_changes_data_and_all_spec_hashes() -> None:
    first_arena = ModalPrimitiveArena(pairs_per_template=2, generation_seed=101)
    second_arena = ModalPrimitiveArena(pairs_per_template=2, generation_seed=202)
    first = first_arena.dataset(
        ModalFamily.GRID_RELATION,
        ArenaSplit.TRAIN_DISCOVERY,
    )
    second = second_arena.dataset(
        ModalFamily.GRID_RELATION,
        ArenaSplit.TRAIN_DISCOVERY,
    )
    assert first_arena.arena_spec_hash != second_arena.arena_spec_hash
    assert first.dataset_spec_hash != second.dataset_spec_hash
    assert not torch.equal(first[0]["inputs"], second[0]["inputs"])


def test_complete_template_splits_have_zero_overlap_and_strict_depth() -> None:
    audit = _small_arena().audit()
    assert audit.zero_template_overlap
    assert audit.held_out_depth_strictly_deeper
    assert audit.held_out_composition_within_discovery_depth
    assert audit.held_out_atoms_seen_in_discovery
    assert audit.all_samples_valid
    assert audit.all_counterbalanced_pairs_valid
    assert audit.schedule_exact_a_revisit
    assert not audit.confirmatory_test_created

    for family in ModalFamily:
        family_hashes = audit.split_template_hashes[family.value]
        graph_sets = [set(family_hashes[split.value]) for split in ArenaSplit]
        assert sum(len(values) for values in graph_sets) == len(
            set().union(*graph_sets)
        )
        assert all(
            not overlap
            for overlap in audit.pairwise_template_overlap[family.value].values()
        )
        depths = audit.depth_ranges[family.value]
        discovery = depths[ArenaSplit.TRAIN_DISCOVERY.value]
        composition = depths[ArenaSplit.HELD_OUT_COMPOSITION.value]
        held_depth = depths[ArenaSplit.HELD_OUT_DEPTH.value]
        assert composition[1] <= discovery[1] < held_depth[0]


@pytest.mark.parametrize(
    ("family", "layout", "source", "logical_shape"),
    (
        (
            ModalFamily.GRID_RELATION,
            PrimitiveLayout.GRID,
            PrimitiveSource.VISION,
            (2, 12, 12),
        ),
        (
            ModalFamily.TEMPORAL_ORDER,
            PrimitiveLayout.SEQUENCE,
            PrimitiveSource.TEMPORAL,
            (32, 3),
        ),
        (
            ModalFamily.DISTANT_BINDING,
            PrimitiveLayout.SET,
            PrimitiveSource.LANGUAGE,
            (16, 6),
        ),
    ),
)
def test_interface_specs_and_flattening_match_geometry_aware_branches(
    family: ModalFamily,
    layout: PrimitiveLayout,
    source: PrimitiveSource,
    logical_shape: tuple[int, ...],
) -> None:
    arena = _small_arena()
    dataset = arena.dataset(family, ArenaSplit.HELD_OUT_DEPTH)
    spec = arena.interface(family)
    sample = dataset[0]
    assert spec is dataset.interface_spec
    assert spec.layout is layout
    assert spec.source_type is source
    assert sample["inputs"].shape == (spec.input_features,)
    assert dataset.unflatten(sample["inputs"]).shape == logical_shape

    batch = next(iter(DataLoader(dataset, batch_size=2, shuffle=False)))
    branch = GeometryAwarePatternBranch(spec, tokens=8, dimension=48)
    encoded = branch(batch["inputs"])
    assert encoded.shape == (2, 8, 48)


@pytest.mark.parametrize("family", tuple(ModalFamily))
@pytest.mark.parametrize("split", tuple(ArenaSplit))
def test_counterbalanced_pairs_remove_mean_norm_and_marginal_shortcuts(
    family: ModalFamily,
    split: ArenaSplit,
) -> None:
    dataset = _small_arena().dataset(family, split)
    audit = dataset.counterbalance_audit()
    assert audit["all_pairs_valid"] is True
    assert audit["pairs"] == len(dataset.templates) * dataset.pairs_per_template
    for first_index, second_index in dataset.pair_indices.values():
        first = dataset[first_index]
        second = dataset[second_index]
        first_metadata = dataset.metadata(first_index)
        second_metadata = dataset.metadata(second_index)
        assert {int(first["target"].item()), int(second["target"].item())} == {0, 1}
        assert first_metadata.marginal_hash == second_metadata.marginal_hash
        assert first_metadata.template_hash == second_metadata.template_hash
        first_geometry = dataset.unflatten(first["inputs"])
        second_geometry = dataset.unflatten(second["inputs"])
        assert torch.equal(
            _feature_marginals(family, first_geometry),
            _feature_marginals(family, second_geometry),
        )
        assert torch.allclose(first_geometry.mean(), second_geometry.mean())
        assert torch.allclose(
            torch.linalg.vector_norm(first_geometry),
            torch.linalg.vector_norm(second_geometry),
        )


def test_binding_depth_uses_explicitly_incompatible_distractors() -> None:
    dataset = _small_arena().dataset(
        ModalFamily.DISTANT_BINDING,
        ArenaSplit.HELD_OUT_DEPTH,
    )
    for index in range(len(dataset)):
        geometry = dataset.unflatten(dataset[index]["inputs"])
        blueprint = dataset.metadata(index).blueprint
        distractors = geometry[:, 2] == 1.0
        assert int(distractors.sum().item()) == blueprint.distractors
        assert torch.count_nonzero(geometry[distractors, 3]) == 0


def test_schedule_is_exact_a_b_c_a_revisit_without_feature_task_ids() -> None:
    arena = _small_arena()
    schedule = arena.schedule(ArenaSplit.TRAIN_DISCOVERY)
    expected = (
        ModalFamily.GRID_RELATION,
        ModalFamily.TEMPORAL_ORDER,
        ModalFamily.DISTANT_BINDING,
        ModalFamily.GRID_RELATION,
    )
    assert schedule.family_order == expected
    assert schedule.exact_a_revisit
    assert not schedule.confirmatory_test
    datasets = arena.schedule_datasets(ArenaSplit.TRAIN_DISCOVERY)
    assert datasets[0] is datasets[-1]
    assert schedule.stages[0].dataset_spec_hash == schedule.stages[-1].dataset_spec_hash
    assert all(set(dataset[0]) == {"inputs", "target"} for dataset in datasets)


def test_blueprints_manifests_hashes_and_corruption_detection() -> None:
    arena = _small_arena()
    hashes: set[str] = set()
    for family in ModalFamily:
        dataset: ModalArenaDataset = arena.dataset(
            family,
            ArenaSplit.HELD_OUT_COMPOSITION,
        )
        manifest = dataset.manifest()
        assert manifest["contains_opaque_task_id"] is False
        assert manifest["confirmatory_test"] is False
        assert manifest["dataset_spec_hash"] == dataset.dataset_spec_hash
        for blueprint in dataset.blueprints:
            arena.validate_blueprint(blueprint)
            assert len(blueprint.template_hash) == 64
            assert len(blueprint.template_spec_hash) == 64
            assert not blueprint.confirmatory_test
            hashes.add(blueprint.template_spec_hash)

        clean = dataset[0]
        dataset.validate_sample(0, clean)
        corrupted = _clone_sample(clean)
        corrupted["inputs"][0] += 0.125
        with pytest.raises(ModalArenaCorruptionError, match="hash|marginal"):
            dataset.validate_sample(0, corrupted)
        blueprint = dataset.metadata(0).blueprint
        with pytest.raises(ModalArenaCorruptionError, match="blueprint"):
            arena.validate_blueprint(replace(blueprint, template_hash="0" * 64))
    assert len(hashes) == 9


def _feature_marginals(family: ModalFamily, geometry: Tensor) -> Tensor:
    if family is ModalFamily.GRID_RELATION:
        return torch.sort(geometry.reshape(geometry.shape[0], -1), dim=1).values
    return torch.sort(geometry, dim=0).values.transpose(0, 1)


def _clone_sample(sample: dict[str, Tensor]) -> dict[str, Tensor]:
    return {name: tensor.clone() for name, tensor in sample.items()}
