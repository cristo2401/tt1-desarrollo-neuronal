from __future__ import annotations

from neurodev_phase2.development.identity import evolve_snapshot, initial_snapshot
from neurodev_phase2.models.dynamic_mlp import DynamicMLP
from neurodev_phase2.morphisms.prune_linear import compact_linear
from neurodev_phase2.morphisms.widen_linear import widen_linear


def test_surviving_ids_persist_and_retired_ids_are_not_reused() -> None:
    model = DynamicMLP(16, 8, 3)
    first = initial_snapshot(model, ("hidden",))
    widened = widen_linear(model, 10, "birth")
    second = evolve_snapshot(
        first,
        widened.model,
        "birth",
        "hidden",
        parent_indices=(0, 1),
    )
    compacted = compact_linear(widened.model, (1, 8), "death")
    third = evolve_snapshot(
        second,
        compacted.model,
        "death",
        "hidden",
        kept_indices=(0, 2, 3, 4, 5, 6, 7, 9),
    )
    original_ids = {unit.unit_id for unit in first.units}
    second_ids = {unit.unit_id for unit in second.units}
    third_ids = {unit.unit_id for unit in third.units if unit.status == "ACTIVE"}
    assert original_ids.issubset(second_ids)
    assert third.architecture_version == 2
    assert set(third.retired_unit_ids).isdisjoint(third_ids)
    assert not set(third.retired_unit_ids).isdisjoint(second_ids)
    assert {unit.unit_id for unit in third.units if unit.status == "RETIRED"} == set(
        third.retired_unit_ids
    )
