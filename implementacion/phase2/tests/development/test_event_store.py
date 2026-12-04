from __future__ import annotations

from pathlib import Path

from neurodev_phase2.development.events import JsonlStructuralEvents, StructuralEventType


def test_structural_events_use_phase1_append_only_store(tmp_path: Path) -> None:
    events = JsonlStructuralEvents(tmp_path / "events.jsonl", "run-p2")
    events.emit(StructuralEventType.STRUCTURE_PROPOSED, "mutation-1", action_type="WIDEN")
    events.emit(StructuralEventType.CANDIDATE_BUILT, "mutation-1", params_after=123)
    records = list(events.store.records())
    assert [record["event_type"] for record in records] == [
        "STRUCTURE_PROPOSED",
        "CANDIDATE_BUILT",
    ]
    assert records[0]["payload"]["mutation_id"] == "mutation-1"
