"""Freeze terminal e inmutable de la evidencia Phase 4.6."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from neurodev_phase46.io import canonical_sha256, read_json, sha256_file, write_json


def create_final_freeze(project: Path, config: dict[str, Any]) -> dict[str, Any]:
    canonical = project / "artifacts" / "canonical"
    analysis_dir = canonical / "analysis"
    path = analysis_dir / "final_freeze.json"
    if path.exists():
        return read_json(path)
    preregistration = read_json(project / "artifacts" / "preregistration_freeze.json")
    controller = read_json(project / "artifacts" / "discovery" / "controller_freeze.json")
    manifest = read_json(canonical / "manifest.json")
    aggregate = read_json(analysis_dir / "aggregate.json")
    artifacts = {
        "lives.jsonl": sha256_file(canonical / "lives.jsonl"),
        "manifest.json": sha256_file(canonical / "manifest.json"),
        "pruning_probe.json": sha256_file(canonical / "pruning_probe.json"),
        "analysis/aggregate.json": sha256_file(analysis_dir / "aggregate.json"),
        "analysis/SCIENTIFIC_REPORT.md": sha256_file(
            analysis_dir / "SCIENTIFIC_REPORT.md"
        ),
        "analysis/learned_effects_by_domain.png": sha256_file(
            analysis_dir / "learned_effects_by_domain.png"
        ),
        "analysis/structural_actions.png": sha256_file(
            analysis_dir / "structural_actions.png"
        ),
    }
    payload: dict[str, Any] = {
        "schema_version": "4.6.0",
        "status": "FINAL_FROZEN",
        "scientific_verdict": aggregate["gate"],
        "created_at_unix": time.time(),
        "preregistration_freeze_sha256": preregistration["freeze_sha256"],
        "controller_freeze_sha256": controller["freeze_sha256"],
        "controller_state_sha256": controller["controller_state_sha256"],
        "records_sha256": manifest["records_sha256"],
        "analysis_sha256": aggregate["analysis_sha256"],
        "artifact_hashes": artifacts,
        "lives": manifest["lives"],
        "integrity_passed": aggregate["integrity"]["passed"],
        "official_test_used": False,
        "validation_used": False,
        "controller_updated_during_evaluation": False,
        "gate_checks": aggregate["scientific_checks"],
        "config_schema": config["schema_version"],
    }
    payload["freeze_sha256"] = canonical_sha256(payload)
    write_json(path, payload)
    return payload

