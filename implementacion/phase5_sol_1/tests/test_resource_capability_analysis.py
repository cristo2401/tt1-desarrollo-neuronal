from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from neurodev_phase5sol1.resource_capability_analysis import (
    RESOURCE_CAPABILITY_ANALYSIS_SCHEMA,
    ResourceCapabilityAnalysisError,
    analyze_resource_capability_artifacts,
    load_resource_capability_artifact,
    write_resource_capability_analysis,
)
from neurodev_phase5sol1.resource_capability_pilot import (
    ResourceCapabilityConfig,
    run_resource_capability_pilot,
    write_resource_capability_artifact,
)
from neurodev_phase5sol1.resource_controls import ResourceControlKind


def _tiny_config() -> ResourceCapabilityConfig:
    return ResourceCapabilityConfig(
        pairs_per_split=2,
        batch_size=2,
        optimizer_updates=2,
        device="cpu",
    )


def _rehash(payload: dict[str, object]) -> None:
    payload.pop("artifact_payload_sha256", None)
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    payload["artifact_payload_sha256"] = hashlib.sha256(encoded.encode()).hexdigest()


def _artifacts(tmp_path: Path) -> tuple[ResourceCapabilityConfig, tuple[Path, ...]]:
    config = _tiny_config()
    paths: list[Path] = []
    for seed in (71, 72):
        path = tmp_path / f"seed_{seed}.json"
        write_resource_capability_artifact(
            path, run_resource_capability_pilot(seed=seed, config=config)
        )
        paths.append(path)
    return config, tuple(paths)


def test_resource_analysis_is_exact_paired_and_underpowered_for_two_seeds(
    tmp_path: Path,
) -> None:
    config, paths = _artifacts(tmp_path)
    payload = analyze_resource_capability_artifacts(
        paths,
        expected_seeds=(71, 72),
        expected_config=config,
        bootstrap_replicates=200,
        bootstrap_seed=911,
    )

    assert payload["schema_version"] == RESOURCE_CAPABILITY_ANALYSIS_SCHEMA
    assert payload["observed_runs"] == payload["expected_runs"] == 2
    assert payload["observed_artifacts"] == payload["expected_artifacts"] == 2
    assert payload["observed_condition_cells"] == payload["expected_condition_cells"] == 8
    assert payload["confirmatory_claims_allowed"] is False
    assert payload["nulls_imputed"] is False
    summaries = payload["condition_summaries"]
    assert isinstance(summaries, dict)
    assert set(summaries) == {kind.value for kind in ResourceControlKind}
    target = summaries[ResourceControlKind.TARGET.value]
    assert target["two_probe_accuracy_auc"]["n"] == 2
    assert payload["auc_definition"]["full_learning_curve_auc_available"] is False
    contrasts = payload["paired_contrasts"]
    assert isinstance(contrasts, dict)
    assert len(contrasts) == 3
    for metrics in contrasts.values():
        assert metrics["final_accuracy"]["evidence_status"] == "UNDERPOWERED"
        assert metrics["final_accuracy"]["n"] == 2
        assert metrics["resident_parameters"]["n"] == 2
    assert payload["decision_gate"]["status"] == "UNDERPOWERED"


def test_resource_analysis_rejects_missing_duplicate_config_and_tamper(tmp_path: Path) -> None:
    config, paths = _artifacts(tmp_path)
    with pytest.raises(ResourceCapabilityAnalysisError, match="seed grid mismatch"):
        analyze_resource_capability_artifacts(
            paths[:1], expected_seeds=(71, 72), expected_config=config, bootstrap_replicates=100
        )
    with pytest.raises(ResourceCapabilityAnalysisError, match="duplicate"):
        analyze_resource_capability_artifacts(
            (paths[0], paths[0]),
            expected_seeds=(71,),
            expected_config=config,
            bootstrap_replicates=100,
        )
    other = ResourceCapabilityConfig(
        pairs_per_split=2,
        batch_size=2,
        optimizer_updates=3,
        device="cpu",
    )
    with pytest.raises(ResourceCapabilityAnalysisError, match="config differs"):
        analyze_resource_capability_artifacts(
            paths, expected_seeds=(71, 72), expected_config=other, bootstrap_replicates=100
        )
    corrupted = json.loads(paths[0].read_text(encoding="utf-8"))
    corrupted["seed"] = 999
    paths[0].write_text(json.dumps(corrupted), encoding="utf-8")
    with pytest.raises(ResourceCapabilityAnalysisError, match="payload hash mismatch"):
        load_resource_capability_artifact(paths[0])


def test_resource_analysis_writer_is_hash_checked_and_exclusive(tmp_path: Path) -> None:
    config, paths = _artifacts(tmp_path)
    payload = analyze_resource_capability_artifacts(
        paths,
        expected_seeds=(71, 72),
        expected_config=config,
        bootstrap_replicates=100,
    )
    destination = tmp_path / "analysis.json"
    digest = write_resource_capability_analysis(destination, payload)
    assert len(digest) == 64
    assert json.loads(destination.read_text(encoding="utf-8")) == payload
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        write_resource_capability_analysis(destination, payload)
    corrupted = dict(payload)
    corrupted["observed_runs"] = 0
    with pytest.raises(ResourceCapabilityAnalysisError, match="hash mismatch"):
        write_resource_capability_analysis(tmp_path / "bad.json", corrupted)


def test_six_artifacts_declare_twenty_four_complete_condition_cells(tmp_path: Path) -> None:
    config = _tiny_config()
    seeds = (59701, 59702, 59703, 59704, 59705, 59706)
    paths: list[Path] = []
    for seed in seeds:
        path = tmp_path / f"seed_{seed}.json"
        write_resource_capability_artifact(
            path, run_resource_capability_pilot(seed=seed, config=config)
        )
        paths.append(path)

    payload = analyze_resource_capability_artifacts(
        paths,
        expected_seeds=seeds,
        expected_config=config,
        bootstrap_replicates=200,
        bootstrap_seed=59701001,
    )
    assert payload["observed_artifacts"] == payload["expected_artifacts"] == 6
    assert payload["observed_condition_cells"] == payload["expected_condition_cells"] == 24
    assert payload["decision_gate"]["status"] in {"PASSED", "FAILED"}


@pytest.mark.parametrize("tamper", ["receipt", "training_stream", "probe_stream"])
def test_resource_loader_recomputes_work_and_stream_hashes(tmp_path: Path, tamper: str) -> None:
    _, paths = _artifacts(tmp_path)
    payload = json.loads(paths[0].read_text(encoding="utf-8"))
    if tamper == "receipt":
        row = payload["conditions"][ResourceControlKind.TARGET.value]
        row["work_receipt"]["observed"]["optimizer_updates"] = 0
        row["work_receipt"]["is_exact"] = True
        row["work_receipt_sha256"] = hashlib.sha256(
            json.dumps(
                row["work_receipt"],
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode()
        ).hexdigest()
    elif tamper == "training_stream":
        payload["dataset"]["training_stream_sha256"] = "a" * 64
    else:
        payload["dataset"]["probe_batch_sha256"] = "b" * 64
    _rehash(payload)
    paths[0].write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ResourceCapabilityAnalysisError, match="work|stream"):
        load_resource_capability_artifact(paths[0])
