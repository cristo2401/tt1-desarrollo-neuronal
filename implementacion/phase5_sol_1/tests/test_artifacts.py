from __future__ import annotations

import json

import pytest

from neurodev_phase5sol1.artifacts import (
    CapabilityMetric,
    DiscoveryRunArtifact,
    RunIdentity,
    RunMetrics,
    load_run_artifact,
)


def _artifact() -> DiscoveryRunArtifact:
    digest = "a" * 64
    metric = CapabilityMetric(0.5, 0.7, -0.1, 0.6, -0.1, 0.55, 0.75, 10)
    return DiscoveryRunArtifact(
        identity=RunIdentity(9001, 59101, "FULL_INHERITED", "LIFECYCLE_CQL"),
        technical_status="PASS",
        config_sha256=digest,
        source_sha256=digest,
        upstream_sha256={"donor": digest},
        arena_sha256={"train": digest},
        frozen_state_sha256_before=digest,
        frozen_state_sha256_after=digest,
        metrics=RunMetrics(0.5, 0.6, 0.55, -0.1, -0.1, 0.1, {"copy": metric}),
        resources={"training_macs": 10.0},
        actions=[],
        runtime={"device": "cpu"},
    )


def test_artifact_roundtrip_and_hash(tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = tmp_path / "run.json"
    _artifact().write(path)
    loaded = load_run_artifact(path)
    assert loaded["technical_status"] == "PASS"
    json.dumps(loaded, allow_nan=False)


def test_tampering_is_detected(tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = tmp_path / "run.json"
    _artifact().write(path)
    payload = json.loads(path.read_text())
    payload["technical_status"] = "FAILED_TECHNICAL"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="hash mismatch"):
        load_run_artifact(path)


def test_artifact_writer_is_atomic_and_exclusive(tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = tmp_path / "run.json"
    _artifact().write(path)
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        _artifact().write(path)
    assert path.read_bytes() == original


def test_passing_frozen_inference_must_be_immutable() -> None:
    base = _artifact()
    with pytest.raises(ValueError, match="preserve"):
        DiscoveryRunArtifact(
            identity=base.identity,
            technical_status="PASS",
            config_sha256=base.config_sha256,
            source_sha256=base.source_sha256,
            upstream_sha256=base.upstream_sha256,
            arena_sha256=base.arena_sha256,
            frozen_state_sha256_before="a" * 64,
            frozen_state_sha256_after="b" * 64,
            metrics=base.metrics,
            resources=base.resources,
            actions=base.actions,
            runtime=base.runtime,
        )
