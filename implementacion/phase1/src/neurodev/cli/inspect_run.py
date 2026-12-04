"""Inspect immutable run identity, event counts and Parquet metric summaries."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from neurodev.observability.event_store import EventStore
from neurodev.observability.metric_store import read_metrics


def inspect(run_dir: Path) -> dict[str, object]:
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    events = list(EventStore(run_dir / "events.jsonl", fsync=False).records())
    metrics = read_metrics(run_dir / "metrics")
    return {
        "run_id": manifest["run_id"],
        "experiment_id": manifest["experiment_id"],
        "architecture_hash": manifest["architecture_hash_initial"],
        "event_count": len(events),
        "events_by_type": dict(sorted(Counter(event["event_type"] for event in events).items())),
        "metric_rows": metrics.height,
        "metric_names": (
            [] if metrics.is_empty() else sorted(metrics["metric_name"].unique().to_list())
        ),
        "has_summary": (run_dir / "summary.json").is_file(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    print(json.dumps(inspect(args.run_dir), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
