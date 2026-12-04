from __future__ import annotations

from neurodev.core.events import ScopeType

from neurodev_phase5.observability.events import AnatomyEventStore, AnatomyEventType


def test_routing_event_payload_is_replayable(tmp_path) -> None:
    events = AnatomyEventStore(tmp_path / "events.jsonl", "run-p5", fsync=False)
    events.emit(
        AnatomyEventType.ROUTE_DECISION_SUMMARY,
        scope_type=ScopeType.MODULE,
        scope_id="router-0",
        global_step=500,
        router_id="router-0",
        route_group_id="group-0",
        selected_module_ids=["conv"],
        flops_all=700,
        flops_active=100,
        task_id_for_analysis_only="LOCAL",
        task_id_given_to_router=False,
    )
    assert events.store.validate() == 1
    record = next(events.store.records())
    assert record["payload"]["task_id_given_to_router"] is False
