from __future__ import annotations

import contextlib
import os
import time
from pathlib import Path

from galaxy35.common import core_files, initialize, put, resource_guard
from galaxy35.common import settings as base_settings
from neurodev_galaxy2.durability import load_json, save_json
from neurodev_galaxy2.provenance import file_sha256

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts"
SCHEMA = "galaxy35-r2-established-private-v1"


def initialize_worker(device):
    # CPU AdamW can otherwise query a CUDA stream through its health check.
    # Spawned workers have no CUDA context; hide CUDA before their first query.
    import torch

    if str(device) == "cpu":
        if torch.cuda.is_initialized():
            raise RuntimeError("CPU worker already owns a CUDA context")
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    initialize()


def settings():
    return {
        **base_settings(),
        "schema": SCHEMA,
        "namespace": "GALAXY35_R2_E_20261016",
        "updates": 256,
        "horizons": [64, 256],
        "prior_development_fits": 207,
        "maximum_new_fits": 126,
        "maximum_active_seconds": 21600,
        "maximum_session_seconds": 7200,
        "maximum_additional_disk_gib": 50,
        "qualification_accuracy": 0.85,
        "qualification_fraction": 0.8,
        "used_fraction": 0.5,
        "use_rms_threshold": 1e-4,
        "opportunity_threshold": 0.005,
        "minimum_pair_coverage": 0.8,
        "reserved_cohort_opened": False,
        "automatic_deployment_allowed": False,
    }


def freeze_data(catalog):
    from neurodev_galaxy2.contracts import canonical_sha256

    paths = core_files() + [ROOT / "PROTOCOL.md", ROOT / "env.sh", ROOT / "run.sh"]
    paths += [
        ROOT / "src/galaxy35r2" / (n + ".py")
        for n in ("common", "catalog", "runtime", "experiment", "analysis", "cli")
    ]
    paths += [ROOT.parents[1] / "src/galaxy35/analysis.py"]
    paths += list((ROOT.parent / "r1/src/galaxy35r1").glob("*.py"))
    return put(
        ART / "data_freeze.json",
        {
            "files": {str(p): file_sha256(p) for p in paths},
            "settings": settings(),
            "catalog_sha256": canonical_sha256(catalog),
            "backend": load_json(ART / "hardware_benchmark.json"),
            "prior_manifest_sha256": file_sha256(
                ROOT.parent / "r1/artifacts/delivery_manifest.json"
            ),
        },
    )


def verify_freeze():
    from neurodev_galaxy2.contracts import canonical_sha256

    value = load_json(ART / "data_freeze.json")
    if value["settings"] != settings():
        raise ValueError("frozen configuration changed")
    if value["backend"] != load_json(ART / "hardware_benchmark.json"):
        raise ValueError("frozen backend changed")
    for path, digest in value["files"].items():
        if file_sha256(Path(path)) != digest:
            raise ValueError(f"frozen dependency changed: {path}")
    if canonical_sha256(load_json(ART / "catalog.json")) != value["catalog_sha256"]:
        raise ValueError("catalog changed")
    return value


@contextlib.contextmanager
def session(stage, seconds):
    ART.mkdir(parents=True, exist_ok=True)
    resource_guard(ART)
    path = ART / "session_ledger.json"
    ledger = (
        load_json(path) if path.exists() else {"sessions": [], "active_seconds": 0.0}
    )
    for old in ledger["sessions"]:
        if old.get("status") == "RUNNING":
            old["status"] = "INTERRUPTED_CONSERVATIVE_CHARGE"
            ledger["active_seconds"] += old["reserved_seconds"]
    remaining = settings()["maximum_active_seconds"] - ledger["active_seconds"]
    if not 0 < seconds <= 7200 or remaining <= 0:
        raise RuntimeError("session/campaign budget exhausted")
    start = time.perf_counter()
    record = {
        "stage": stage,
        "status": "RUNNING",
        "reserved_seconds": min(seconds, remaining),
    }
    ledger["sessions"].append(record)
    save_json(path, ledger)
    try:
        yield start + min(seconds, remaining)
    finally:
        elapsed = time.perf_counter() - start
        record.update(status="FINISHED", seconds=elapsed)
        ledger["active_seconds"] += elapsed
        save_json(path, ledger)


def check_establishment(records):
    qualified = [r for r in records if r["qualified"]]
    used = [r for r in qualified if r["use"]["used"]]
    layouts = sorted({r["query"]["layout"] for r in used})
    fraction = len(qualified) / max(1, len(records))
    use_fraction = len(used) / max(1, len(qualified))
    passed = fraction >= 0.8 and use_fraction >= 0.5 and len(layouts) == 3
    return {
        "passed": passed,
        "attempted": len(records),
        "qualified": len(qualified),
        "used": len(used),
        "qualified_fraction": fraction,
        "used_fraction_among_qualified": use_fraction,
        "used_layouts": layouts,
        "criteria": {"qualified_fraction": 0.8, "used_fraction": 0.5, "layouts": 3},
    }
