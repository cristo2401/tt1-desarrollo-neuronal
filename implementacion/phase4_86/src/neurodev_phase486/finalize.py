"""Cierre criptográfico de Phase 4.86."""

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
    analysis = read_json(canonical / "analysis" / "aggregate.json")
    prereg = read_json(project / "artifacts" / "preregistration_freeze.json")
    controller = read_json(project / "artifacts" / "controller_genome" / "controller_freeze.json")
    manifest = read_json(canonical / "manifest.json")
    names = (
        "lives.jsonl",
        "manifest.json",
        "pruning_probe.json",
        "analysis/aggregate.json",
        "analysis/SCIENTIFIC_REPORT.md",
        "analysis/phase486_effects.png",
    )
    payload: dict[str, Any] = {
        "schema_version": "4.86.0",
        "status": "FINAL_FROZEN",
        "created_at_unix": time.time(),
        "config_schema": str(config["schema_version"]),
        "scientific_verdict": str(analysis["gate"]),
        "gate_checks": analysis["scientific_checks"],
        "integrity_passed": bool(analysis["integrity"]["passed"]),
        "lives": int(manifest["lives"]),
        "records_sha256": str(manifest["records_sha256"]),
        "analysis_sha256": str(analysis["analysis_sha256"]),
        "preregistration_freeze_sha256": str(prereg["freeze_sha256"]),
        "controller_freeze_sha256": str(controller["freeze_sha256"]),
        "official_test_used": False,
        "validation_used": False,
        "artifact_hashes": {name: sha256_file(canonical / name) for name in names},
    }
    payload["freeze_sha256"] = canonical_sha256(payload)
    write_json(output, payload)
    return payload
