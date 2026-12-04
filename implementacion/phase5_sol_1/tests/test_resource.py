from __future__ import annotations

import dataclasses

import pytest

from neurodev_phase5sol1.resource import (
    ResourceBudget,
    ResourceEvent,
    ResourceKind,
    ResourceLedger,
)


def test_ledger_separates_training_and_search_and_chains_events() -> None:
    ledger = ResourceLedger(resident_parameters=100)
    ledger.observe_active_parameters(40)
    ledger.record(ResourceKind.TASK_FORWARD_MAC, 10.0, stage="a", condition="full")
    ledger.record(ResourceKind.TASK_BACKWARD_MAC, 20.0, stage="a", condition="full")
    ledger.record(ResourceKind.CONTROLLER_FORWARD_MAC, 3.0, stage="a", condition="full")
    ledger.record(ResourceKind.SHADOW_PROBE_MAC, 7.0, stage="a", condition="full")
    ledger.observe_runtime(wall_seconds=1.5, gpu_seconds=1.0, peak_vram_bytes=123)

    state = ledger.snapshot()
    assert state.training_macs == 30.0
    assert state.search_macs == 10.0
    assert state.active_parameters_peak == 40
    assert state.event_count == 4
    assert state.chain_head != "0" * 64
    ledger.validate_chain()


def test_budget_breaches_are_hard_and_independent() -> None:
    ledger = ResourceLedger(resident_parameters=101)
    ledger.observe_active_parameters(80)
    ledger.record(ResourceKind.TASK_FORWARD_MAC, 20.0, stage="a", condition="full")
    ledger.record(ResourceKind.SHADOW_PROBE_MAC, 30.0, stage="a", condition="full")
    budget = ResourceBudget(
        maximum_resident_parameters=100,
        maximum_active_parameters=90,
        maximum_training_macs=100.0,
        maximum_search_macs=25.0,
        maximum_environment_interactions=10,
        maximum_structural_actions=5,
    )
    assert ledger.breaches(budget) == ("RESIDENT_PARAMETERS", "SEARCH_MACS")


def test_corruption_is_detected() -> None:
    ledger = ResourceLedger(resident_parameters=10)
    event = ledger.record(ResourceKind.PARAMETER_STEP, 1.0, stage="a", condition="full")
    ledger._events[0] = dataclasses.replace(event, amount=2.0)
    with pytest.raises(ValueError, match="corruption"):
        ledger.validate_chain()


@pytest.mark.parametrize("amount", [-1.0, float("nan"), float("inf")])
def test_resource_amount_must_be_valid(amount: float) -> None:
    with pytest.raises(ValueError):
        ResourceEvent.create(
            index=0,
            kind=ResourceKind.PARAMETER_STEP,
            amount=amount,
            stage="a",
            condition="x",
            previous_hash="0" * 64,
        )
