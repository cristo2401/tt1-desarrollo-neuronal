from __future__ import annotations

from neurodev.core.events import ScopeType

from neurodev_phase4.observability.events import EvolutionEventStore, EvolutionEventType


def test_phase4_event_history_is_append_only_and_replayable(tmp_path) -> None:
    events = EvolutionEventStore(tmp_path / "events.jsonl", "run-p4", fsync=False)
    events.emit(
        EvolutionEventType.GENOME_MUTATED,
        scope_type=ScopeType.ORGANISM,
        scope_id="child",
        generation=2,
        island_id="island-0",
        parent_genome_id="parent",
        child_genome_id="child",
        mutated_blocks=["development"],
        mutated_gene_ids=["gene-00"],
        noise_vector_hash="abc",
        sigma_by_block={"development": 0.1},
        clip_count=0,
    )
    assert events.store.validate() == 1
    record = next(events.store.records())
    assert record["event_type"] == "GENOME_MUTATED"
    assert record["payload"]["parent_genome_id"] == "parent"
