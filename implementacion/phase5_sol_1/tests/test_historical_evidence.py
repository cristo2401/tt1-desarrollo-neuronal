from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from neurodev_phase5sol1.historical_evidence import (
    CATALOG_SCHEMA,
    REFERENCE_MANIFEST_SHA256,
    Comparability,
    EvidenceStatus,
    HistoricalEvidenceError,
    canonical_json_bytes,
    load_historical_evidence,
    load_reference_historical_evidence,
)

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = WORKSPACE_ROOT / "phase5_sol_1/configs/historical_evidence_manifest.json"


@pytest.fixture(scope="module")
def catalog():  # type: ignore[no-untyped-def]
    return load_reference_historical_evidence(WORKSPACE_ROOT)


def _copy_modified_manifest(tmp_path: Path, mutate) -> tuple[Path, str]:  # type: ignore[no-untyped-def]
    payload = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    mutate(payload)
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "historical_evidence_manifest.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def test_reference_catalog_is_complete_hashed_and_json_primitive(catalog) -> None:  # type: ignore[no-untyped-def]
    assert catalog.manifest_sha256 == REFERENCE_MANIFEST_SHA256
    assert {item.comparator_id for item in catalog.comparators} == {
        "PHASE5_CANONICAL",
        "PHASE5_85_DUAL",
        "PHASE5_86_FULL_INHERITED_DUAL",
        "PHASE5_89_GATED_MODAL_STAGED",
        "PHASE5_SOL_V12_ALGEBRA",
    }
    payload = catalog.audited_payload()
    assert payload["schema"] == CATALOG_SCHEMA
    embedded_hash = payload.pop("catalog_sha256")
    assert embedded_hash == hashlib.sha256(canonical_json_bytes(payload)).hexdigest()
    json.dumps(catalog.audited_payload(), allow_nan=False, sort_keys=True)


def test_comparability_and_negative_historical_results_are_not_overstated(catalog) -> None:  # type: ignore[no-untyped-def]
    by_id = {item.comparator_id: item for item in catalog.comparators}

    p589 = by_id["PHASE5_89_GATED_MODAL_STAGED"]
    assert p589.comparison.comparison_class is Comparability.EXTERNAL_PROCESS_BASELINE
    assert p589.comparison.execution_requirement == "EXTERNAL_PROCESS"
    assert not p589.comparison.directly_comparable
    assert not p589.comparison.bridge_equivalent

    sol = by_id["PHASE5_SOL_V12_ALGEBRA"]
    assert sol.comparison.comparison_class is Comparability.DIRECT_PROTOCOL_MATCH
    assert sol.comparison.directly_comparable
    assert sol.claim_status == "DISCOVERY_ONLY_NOT_CONFIRMATORY"

    p585 = by_id["PHASE5_85_DUAL"]
    assert "SUPERIORITY_NOT_ESTABLISHED" in p585.claim_status
    p586 = by_id["PHASE5_86_FULL_INHERITED_DUAL"]
    assert "CORE_CRITERIA_FAILED" in p586.claim_status
    assert all(
        item.comparison.comparison_class is Comparability.CONTEXTUAL_DIFFERENT_PROTOCOL
        for item in (by_id["PHASE5_CANONICAL"], p585, p586)
    )


def test_metrics_keep_semantics_units_seed_unit_ci_and_status(catalog) -> None:  # type: ignore[no-untyped-def]
    metrics = [metric for comparator in catalog.comparators for metric in comparator.metrics]
    assert len(metrics) == 20
    for metric in metrics:
        assert metric.semantic
        assert metric.unit.value
        assert metric.n == len(metric.seeds)
        assert len(set(metric.seeds)) == metric.n
        assert metric.aggregation_unit in {"SEED", "PAIRED_SEED"}
        assert metric.analysis_status
        assert metric.source_sha256

    range_only = next(
        metric
        for metric in metrics
        if metric.metric_id == "sol_full_t2_held_out_composition_auc"
    )
    assert range_only.ci95 is None
    assert range_only.observed_range is not None
    assert range_only.evidence_status is EvidenceStatus.STRUCTURED_VERIFIED_NO_CI

    paired = next(
        metric
        for metric in metrics
        if metric.metric_id == "sol_full_t2_minus_no_pattern_composition_auc"
    )
    assert paired.ci95 is not None
    assert paired.ci95.resamples == 10000
    assert paired.ci95.bootstrap_seed is not None
    assert paired.evidence_status is EvidenceStatus.STRUCTURED_VERIFIED


def test_only_permitted_structured_sources_are_hashed(catalog) -> None:  # type: ignore[no-untyped-def]
    expected_counts = {
        "PHASE5_CANONICAL": 4,
        "PHASE5_85_DUAL": 360,
        "PHASE5_86_FULL_INHERITED_DUAL": 56,
        "PHASE5_89_GATED_MODAL_STAGED": 56,
        "PHASE5_SOL_V12_ALGEBRA": 18,
    }
    for comparator in catalog.comparators:
        assert comparator.source_set.file_count == expected_counts[comparator.comparator_id]
        for source in comparator.source_set.files:
            lowered = source.path.lower()
            assert source.path.endswith((".json", ".jsonl"))
            assert not source.path.endswith(".pt.sha256.json")
            assert "/tests/" not in lowered
            assert "/validation/" not in lowered
            assert "/sealed/" not in lowered
    assert catalog.sealed_evaluation_access == "FORBIDDEN"
    assert catalog.checkpoint_deserialization == "FORBIDDEN"
    assert catalog.narrative_only_evidence == ()


def test_manifest_hash_is_mandatory_and_fails_before_authorizing_changes(tmp_path: Path) -> None:
    changed, _ = _copy_modified_manifest(
        tmp_path,
        lambda payload: payload["comparators"][0].update({"claim_status": "EDITED"}),
    )
    with pytest.raises(HistoricalEvidenceError, match="manifest SHA256 mismatch"):
        load_historical_evidence(
            WORKSPACE_ROOT,
            changed,
            expected_manifest_sha256=REFERENCE_MANIFEST_SHA256,
        )


def test_source_hash_schema_and_missing_metric_fail_closed(tmp_path: Path) -> None:
    changed_hash, changed_hash_sha = _copy_modified_manifest(
        tmp_path / "hash",
        lambda payload: payload["comparators"][0]["documents"][0].update(
            {"sha256": "0" * 64}
        ),
    )
    with pytest.raises(HistoricalEvidenceError, match="document SHA256 mismatch"):
        load_historical_evidence(
            WORKSPACE_ROOT,
            changed_hash,
            expected_manifest_sha256=changed_hash_sha,
        )

    changed_schema, changed_schema_sha = _copy_modified_manifest(
        tmp_path / "schema",
        lambda payload: payload["comparators"][0]["documents"][0]["assertions"][0].update(
            {"equals": "unexpected-schema"}
        ),
    )
    with pytest.raises(HistoricalEvidenceError, match="assertion failed"):
        load_historical_evidence(
            WORKSPACE_ROOT,
            changed_schema,
            expected_manifest_sha256=changed_schema_sha,
        )

    changed_metric, changed_metric_sha = _copy_modified_manifest(
        tmp_path / "metric",
        lambda payload: payload["comparators"][0]["metrics"][0].update(
            {"estimate_pointer": "/metric/does/not/exist"}
        ),
    )
    with pytest.raises(HistoricalEvidenceError, match="missing metric/schema field"):
        load_historical_evidence(
            WORKSPACE_ROOT,
            changed_metric,
            expected_manifest_sha256=changed_metric_sha,
        )


def test_checkpoint_and_sealed_paths_are_rejected_without_opening_them(tmp_path: Path) -> None:
    changed, changed_sha = _copy_modified_manifest(
        tmp_path,
        lambda payload: payload["comparators"][0]["documents"][0].update(
            {"path": "phase5_89/artifacts/canonical/lifetimes/9001_GATED_MODAL_STAGED.pt"}
        ),
    )
    with pytest.raises(HistoricalEvidenceError, match="forbidden evidence file type"):
        load_historical_evidence(
            WORKSPACE_ROOT,
            changed,
            expected_manifest_sha256=changed_sha,
        )
