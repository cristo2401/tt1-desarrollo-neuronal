from __future__ import annotations

import json
from pathlib import Path

import pytest

from neurodev_phase5sol1.provenance import (
    EXPECTED_P589_FAMILIES,
    EXPECTED_P589_SENSOR_TENSORS,
    ManifestError,
    load_upstream_manifest,
    verify_checkpoint_file,
)

PHASE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PHASE_ROOT.parent
MANIFEST_PATH = PHASE_ROOT / "configs" / "upstream_manifest.json"


def test_manifest_pins_exact_historical_surface_and_all_eight_files() -> None:
    manifest = load_upstream_manifest(MANIFEST_PATH)

    assert manifest.repository_root == REPOSITORY_ROOT
    assert manifest.families == EXPECTED_P589_FAMILIES
    assert manifest.sensor_tensors == EXPECTED_P589_SENSOR_TENSORS
    assert tuple(sorted(manifest.checkpoints)) == tuple(range(9001, 9009))
    assert manifest.baseline.execution_boundary == "EXTERNAL_PROCESS"
    assert manifest.baseline.bridge_equivalent is False
    assert manifest.baseline.permitted_bridge_component == "SENSOR_PACKAGE_ONLY"
    for donor_id in range(9001, 9009):
        verified = verify_checkpoint_file(manifest, donor_id)
        assert verified.actual_sha256 == manifest.checkpoint(donor_id).sha256


def test_manifest_cannot_authorize_a_different_condition(tmp_path: Path) -> None:
    payload = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    payload["checkpoint_contract"]["condition"] = "GATED_MODAL_UNSTAGED"
    changed = tmp_path / "upstream_manifest.json"
    changed.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ManifestError, match="GATED_MODAL_STAGED"):
        load_upstream_manifest(changed, repository_root=REPOSITORY_ROOT)


def test_manifest_cannot_widen_the_import_prefixes(tmp_path: Path) -> None:
    payload = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    payload["checkpoint_contract"]["allowed_state_prefixes"].append(
        "genome.substrate."
    )
    changed = tmp_path / "upstream_manifest.json"
    changed.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ManifestError, match="allowed sensory prefix"):
        load_upstream_manifest(changed, repository_root=REPOSITORY_ROOT)
