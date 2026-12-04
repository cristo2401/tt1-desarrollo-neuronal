"""Dense metric storage as independently readable Parquet parts."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from neurodev.observability.schemas import METRIC_SCHEMA, MetricRecord


class MetricStore:
    def __init__(self, directory: Path, *, flush_every: int = 100) -> None:
        if flush_every <= 0:
            raise ValueError("flush_every must be positive")
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self.flush_every = flush_every
        self._buffer: list[MetricRecord] = []
        existing = sorted(self.directory.glob("part-*.parquet"))
        self._next_part = 0 if not existing else int(existing[-1].stem.split("-")[1]) + 1

    def append(self, record: MetricRecord) -> None:
        self._buffer.append(record)
        if len(self._buffer) >= self.flush_every:
            self.flush()

    def flush(self) -> Path | None:
        if not self._buffer:
            return None
        path = self.directory / f"part-{self._next_part:04d}.parquet"
        temporary = path.with_suffix(".parquet.tmp")
        frame = pl.DataFrame(
            [record.to_dict() for record in self._buffer],
            schema=METRIC_SCHEMA,
        )
        frame.write_parquet(temporary, compression="zstd", statistics=True)
        temporary.replace(path)
        self._buffer.clear()
        self._next_part += 1
        return path

    def close(self) -> None:
        self.flush()

    def __enter__(self) -> MetricStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def read_metrics(directory: Path) -> pl.DataFrame:
    parts = sorted(directory.glob("part-*.parquet"))
    if not parts:
        return pl.DataFrame(schema=METRIC_SCHEMA)
    return pl.concat([pl.read_parquet(path) for path in parts], how="vertical_relaxed")

