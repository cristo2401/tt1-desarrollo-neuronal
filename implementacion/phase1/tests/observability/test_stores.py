from pathlib import Path

from neurodev.core.events import Event, EventType, ScopeType
from neurodev.observability.event_store import EventStore
from neurodev.observability.metric_store import MetricStore, read_metrics
from neurodev.observability.schemas import MetricRecord


def test_event_store_appends_and_validates_chronology(tmp_path: Path) -> None:
    store = EventStore(tmp_path / "events.jsonl", fsync=False)
    store.append(
        Event(
            run_id="run_test",
            event_type=EventType.RUN_STARTED,
            scope_type=ScopeType.RUN,
            scope_id="run_test",
            timestamp_ns=1,
        )
    )
    store.append(
        Event(
            run_id="run_test",
            event_type=EventType.RUN_FINISHED,
            scope_type=ScopeType.RUN,
            scope_id="run_test",
            timestamp_ns=2,
        )
    )
    assert store.validate() == 2
    assert [record["event_type"] for record in store.records()] == [
        "RUN_STARTED",
        "RUN_FINISHED",
    ]


def _metric(value: float) -> MetricRecord:
    return MetricRecord(
        run_id="run_test",
        global_step=0,
        epoch=0,
        task_id="task",
        trained_through_task=None,
        split="validation",
        metric_name="accuracy",
        metric_value=value,
        params_total=10,
        params_active=10,
        estimated_flops=20.0,
        vram_current_bytes=0,
        vram_peak_bytes=0,
        gpu_time_seconds=0.0,
        wall_time_seconds=1.0,
        samples_processed=4,
        throughput_samples_second=4.0,
    )


def test_metric_store_writes_queryable_parquet_parts(tmp_path: Path) -> None:
    directory = tmp_path / "metrics"
    with MetricStore(directory, flush_every=2) as store:
        store.append(_metric(0.5))
        store.append(_metric(0.75))
        store.append(_metric(1.0))
    parts = sorted(directory.glob("part-*.parquet"))
    assert [path.name for path in parts] == ["part-0000.parquet", "part-0001.parquet"]
    frame = read_metrics(directory)
    assert frame.height == 3
    assert frame["metric_value"].to_list() == [0.5, 0.75, 1.0]

