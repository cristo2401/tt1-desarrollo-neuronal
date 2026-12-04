from __future__ import annotations

from dataclasses import astuple

from neurodev_phase4.evaluation.scenario_bundle import ScenarioSchedule
from neurodev_phase4.evaluation.task_families import TaskFamilyRegistry


def test_common_random_scenarios() -> None:
    family = TaskFamilyRegistry().get("FMNIST_EVO_5X2")
    first = ScenarioSchedule(10).create(0, family, 3)
    second = ScenarioSchedule(10).create(0, family, 3)
    assert first == second
    assert first.bundle_hash == second.bundle_hash


def test_rng_streams_are_independent() -> None:
    family = TaskFamilyRegistry().get("FMNIST_EVO_5X2")
    scenario = ScenarioSchedule(11).create(0, family, 1).scenarios[0]
    seeds = astuple(scenario.streams)
    assert len(set(seeds)) == 6


def test_scenario_schedule_state_preserves_next_scenario() -> None:
    family = TaskFamilyRegistry().get("FMNIST_EVO_5X2")
    schedule = ScenarioSchedule(12)
    schedule.create(0, family, 1)
    payload = schedule.state_dict()
    restored = ScenarioSchedule(12)
    restored.load_state_dict(payload)
    assert restored.create(1, family, 1) == schedule.create(1, family, 1)
