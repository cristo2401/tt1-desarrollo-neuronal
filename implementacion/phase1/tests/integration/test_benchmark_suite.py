from __future__ import annotations

import json
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[2]
MANIFEST = PROJECT / "data" / "benchmark_suite_manifest.json"


@pytest.mark.data
def test_downloaded_benchmark_suite_manifest_is_complete() -> None:
    if not MANIFEST.is_file():
        pytest.skip("the complementary benchmark suite has not been downloaded")
    payload = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert payload["purpose"] == "download_and_integrity_audit_only_no_training"
    assert set(payload["datasets"]) == {"mnist", "kmnist", "k49", "cifar10", "cifar100"}
    assert payload["datasets"]["mnist"]["train_shape"] == [60_000, 28, 28]
    assert payload["datasets"]["kmnist"]["train_shape"] == [60_000, 28, 28]
    assert payload["datasets"]["cifar10"]["train_shape"] == [50_000, 3, 32, 32]
    assert payload["datasets"]["cifar100"]["train_shape"] == [50_000, 3, 32, 32]
    assert len(payload["datasets"]["k49"]["train_class_counts"]) == 49
    assert len(payload["datasets"]["cifar100"]["train_coarse_class_counts"]) == 20
    for relative_path, metadata in payload["files"].items():
        path = PROJECT / "data" / relative_path
        assert path.stat().st_size == metadata["bytes"]
        assert len(metadata["sha256"]) == 64

