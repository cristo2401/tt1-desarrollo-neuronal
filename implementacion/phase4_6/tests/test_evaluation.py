from __future__ import annotations

from neurodev_phase4.evaluation.task_families import TaskPartition

from neurodev_phase46.evaluation import make_scenario


def test_scenario_is_deterministic_and_partition_specific() -> None:
    left = make_scenario(123, "fashion_evo", TaskPartition.EVO)
    right = make_scenario(123, "fashion_evo", TaskPartition.EVO)
    meta = make_scenario(123, "fashion_meta", TaskPartition.META)
    assert left == right
    assert left.streams != meta.streams
    assert meta.partition is TaskPartition.META

