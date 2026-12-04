"""Auditoría de procedencia sin modificar la fase congelada."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from neurodev_phase45.io import canonical_sha256, read_json, sha256_file


def build_provenance(project: Path, config: dict[str, Any]) -> dict[str, Any]:
    raw = config["provenance"]
    phase4 = (project / str(raw["phase4_root"])).resolve()
    freeze = (project / str(raw["phase4_freeze"])).resolve()
    phase4_config = (project / str(raw["phase4_config"])).resolve()
    protocol = project / "docs" / "PROTOCOL.md"
    canonical_config = project / "configs" / "canonical.yaml"
    freeze_payload = read_json(freeze)
    if freeze_payload.get("status") != "FROZEN":
        raise RuntimeError("Phase 4 global freeze is not marked FROZEN")
    selected = freeze_payload.get("selected_candidates")
    if not isinstance(selected, list) or len(selected) != 12:
        raise RuntimeError("Phase 4 freeze does not contain the 12 preselected candidates")
    snapshots: dict[str, str] = {}
    for seed in config["source_seeds"]:
        for condition in ("EVOLVED_JOINT", "RANDOM_GENOME_SEARCH"):
            run = (
                phase4
                / "artifacts"
                / "neural_campaigns"
                / "canonical"
                / (f"{condition}_seed{int(seed)}")
            )
            for generation in (0, 20):
                candidate = run / f"generation_{generation:03d}.json"
                if candidate.exists():
                    snapshots[str(candidate.relative_to(phase4))] = sha256_file(candidate)
    result = {
        "phase4_freeze_path": str(freeze),
        "phase4_freeze_sha256": sha256_file(freeze),
        "phase4_source_protocol_digest": freeze_payload["source_protocol_digest"],
        "phase4_campaign_root_digest": freeze_payload["campaign_root_digest"],
        "phase4_config_sha256": sha256_file(phase4_config),
        "phase45_protocol_sha256": sha256_file(protocol),
        "phase45_config_sha256": sha256_file(canonical_config),
        "snapshot_sha256": snapshots,
        "official_test_used": False,
        "validation_used_for_transfer": False,
    }
    return {**result, "provenance_sha256": canonical_sha256(result)}
