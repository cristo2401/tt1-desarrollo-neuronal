"""Read-only verification of sealed predecessors and current deliverables."""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import sklearn
import torch
from neurodev_galaxy2.durability import load_json
from neurodev_galaxy2.provenance import file_sha256

from .common import ART, ROOT, put, verify_freeze
from .reporting import verify_manifest


def predecessors():
    base = ROOT.parent / "galaxy_3"
    result = {}
    for version, root, manifest in [
        ("V1", base, base / "artifacts/v1/delivery_manifest.json"),
        *[
            (
                v.upper(),
                base / "revisions" / v,
                base / "revisions" / v / "artifacts/delivery_manifest.json",
            )
            for v in ("r1", "r2", "r3")
        ],
    ]:
        start = time.perf_counter()
        record = load_json(manifest)
        for name, digest in record["files"].items():
            if file_sha256(root / name) != digest:
                raise ValueError(f"predecessor {version} mismatch: {name}")
        result[version] = {
            "files": len(record["files"]),
            "manifest_sha256": file_sha256(manifest),
            "unchanged": True,
        }
        print(
            f"verified {version}: {len(record['files'])} files in {time.perf_counter() - start:.1f}s",
            flush=True,
        )
    return put(ART / "predecessor_verification.json", result)


def release():
    verify_freeze(ART / "pilot")
    verify_manifest(ART / "pilot/learning/freeze.json")
    verify_manifest(ART / "pilot/diagnostics/freeze.json")
    paths = list((ROOT / "src").rglob("*.py")) + list((ROOT / "tests").rglob("*.py"))
    paths += list(ROOT.glob("*.md")) + list(ROOT.glob("*.sh"))
    paths += [
        p
        for p in ART.rglob("*")
        if p.is_file()
        and p.suffix in (".pt", ".json")
        and p.name not in {"delivery_manifest.json", "live_status.json"}
    ]
    payload = {
        "files": {str(p.relative_to(ROOT)): file_sha256(p) for p in sorted(paths)},
        "status": "PILOT_AND_DEVELOPMENT_DIAGNOSTIC_COMPLETED_MAIN_GATED",
        "python": sys.version,
        "environment": sys.prefix,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
        "automatic_deployment_allowed": False,
        "reserved_test_performed": False,
    }
    return put(ART / "delivery_manifest.json", payload)


if __name__ == "__main__":
    if sys.argv[1:] == ["predecessors"]:
        print(json.dumps(predecessors()))
    elif sys.argv[1:] == ["release"]:
        result = release()
        print(json.dumps({"status": result["status"], "files": len(result["files"])}))
    else:
        raise SystemExit("usage: python -m galaxy35.verification predecessors|release")
