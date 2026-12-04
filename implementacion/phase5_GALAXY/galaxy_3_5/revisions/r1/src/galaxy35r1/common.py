from __future__ import annotations

from pathlib import Path

from galaxy35.common import ROOT as BASE
from galaxy35.common import core_files, put
from galaxy35.common import settings as original_settings
from neurodev_galaxy2.durability import load_json
from neurodev_galaxy2.provenance import file_sha256

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts"
SCHEMA = "galaxy35-r1-explicit-private-state-v1"


def settings():
    return {
        **original_settings(),
        "cohort": "GALAXY35_R1_20261015",
        "blocks_per_layout_r1": 6,
        "data_replicas": 4,
        "bootstrap_policies": ["strict", "private"],
        "updates": 256,
        "maximum_session_seconds": 7200,
        "maximum_additional_disk_gib": 30,
        "neural_configurations": 5,
        "development_fits": 45,
        "prior_development_fits": 117,
        "reserved_cohort_opened": False,
        "automatic_deployment_allowed": False,
    }


def verify_predecessor():
    manifest = load_json(BASE / "artifacts/delivery_manifest.json")
    for name, digest in manifest["files"].items():
        if file_sha256(BASE / name) != digest:
            raise ValueError(f"previous GALAXY.3.5 changed: {name}")
    return {
        "files": len(manifest["files"]),
        "manifest": file_sha256(BASE / "artifacts/delivery_manifest.json"),
    }


def freeze():
    paths = core_files() + list((BASE / "src/galaxy35").glob("*.py"))
    paths += [
        ROOT / "src/galaxy35r1" / name
        for name in (
            "common.py",
            "runtime.py",
            "catalog.py",
            "experiment.py",
            "features.py",
            "cli.py",
        )
    ]
    paths += [ROOT / "PROTOCOL.md", ROOT / "run.sh"]
    return put(
        ART / "data_freeze.json",
        {
            "files": {str(p): file_sha256(p) for p in paths},
            "settings": settings(),
            "catalog": file_sha256(ART / "catalog.json"),
            "device": "cpu",
            "predecessor_manifest": file_sha256(
                BASE / "artifacts/delivery_manifest.json"
            ),
        },
    )


def verify_freeze(path=None):
    path = ART / "data_freeze.json" if path is None else path
    manifest = load_json(path)
    for name, digest in manifest["files"].items():
        if file_sha256(Path(name)) != digest:
            raise ValueError(f"frozen revision source changed: {name}")
    if (
        "catalog" in manifest
        and file_sha256(ART / "catalog.json") != manifest["catalog"]
    ):
        raise ValueError("catalog changed")
    return manifest
