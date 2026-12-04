from pathlib import Path

from neurodev_phase3.observability.events import VitalEventStore, VitalEventType


def test_event_history_reconstructs_module_life(tmp_path: Path) -> None:
    events = VitalEventStore(tmp_path / "life.jsonl", "run-p3")
    sequence = (
        VitalEventType.MODULE_BORN,
        VitalEventType.MODULE_IMMATURE,
        VitalEventType.MODULE_MATURED,
        VitalEventType.MODULE_DORMANT,
        VitalEventType.MODULE_REACTIVATED,
        VitalEventType.MODULE_DORMANT,
        VitalEventType.MODULE_DEAD,
    )
    for step, event_type in enumerate(sequence):
        events.emit(event_type, scope_id="module-1", global_step=step * 500)
    records = list(events.store.records())
    assert [record["event_type"] for record in records] == [item.value for item in sequence]
    assert all(record["scope_id"] == "module-1" for record in records)
