"""Freeze terminal de Phase 4.7."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from neurodev_phase46.io import canonical_sha256, read_json, sha256_file, write_json


def finalize(project: Path, config: dict[str, Any]) -> dict[str, Any]:
    canonical = project / "artifacts" / "canonical"
    output = canonical / "analysis" / "final_freeze.json"
    if output.exists():
        return read_json(output)
    prereg = read_json(project / "artifacts" / "preregistration_freeze.json")
    controller = read_json(project / "artifacts" / "discovery" / "controller_freeze.json")
    manifest = read_json(canonical / "manifest.json")
    aggregate = read_json(canonical / "analysis" / "aggregate.json")
    files = {
        "lives.jsonl": sha256_file(canonical / "lives.jsonl"),
        "manifest.json": sha256_file(canonical / "manifest.json"),
        "pruning_probe.json": sha256_file(canonical / "pruning_probe.json"),
        "analysis/aggregate.json": sha256_file(canonical / "analysis" / "aggregate.json"),
        "analysis/SCIENTIFIC_REPORT.md": sha256_file(
            canonical / "analysis" / "SCIENTIFIC_REPORT.md"
        ),
        "analysis/phase47_effects.png": sha256_file(
            canonical / "analysis" / "phase47_effects.png"
        ),
    }
    payload: dict[str, Any] = {
        "schema_version": "4.7.0",
        "status": "FINAL_FROZEN",
        "scientific_verdict": aggregate["gate"],
        "created_at_unix": time.time(),
        "preregistration_freeze_sha256": prereg["freeze_sha256"],
        "controller_freeze_sha256": controller["freeze_sha256"],
        "records_sha256": manifest["records_sha256"],
        "analysis_sha256": aggregate["analysis_sha256"],
        "artifact_hashes": files,
        "lives": manifest["lives"],
        "integrity_passed": aggregate["integrity"]["passed"],
        "gate_checks": aggregate["scientific_checks"],
        "official_test_used": False,
        "validation_used": False,
        "config_schema": config["schema_version"],
    }
    payload["freeze_sha256"] = canonical_sha256(payload)
    write_json(output, payload)
    return payload

