import argparse
from pathlib import Path

from galaxy3r2.common import verify as verify_previous_freeze
from neurodev_galaxy2.durability import load_json
from neurodev_galaxy2.provenance import file_sha256

from galaxy3.common import put

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts"


def verify_previous_delivery():
    verify_previous_freeze()
    for revision in ("r1", "r2"):
        root = ROOT.parent / revision
        for relative, digest in load_json(root / "artifacts/delivery_manifest.json")[
            "files"
        ].items():
            if file_sha256(root / relative) != digest:
                raise ValueError(f"historical delivery changed: {revision}/{relative}")


def freeze():
    verify_previous_delivery()
    files = sorted((ROOT / "src").rglob("*.py")) + sorted((ROOT / "tests").rglob("*.py"))
    files += [ROOT / name for name in ("PROTOCOL.md", "env.sh", "check.sh")]
    return put(
        ART / "freeze.json",
        {
            "files": {str(p): file_sha256(p) for p in files},
            "historical_outcomes_already_observed": True,
            "new_training_performed": False,
        },
    )


def verify():
    verify_previous_delivery()
    for path, digest in load_json(ART / "freeze.json")["files"].items():
        if file_sha256(Path(path)) != digest:
            raise ValueError(f"review freeze changed: {path}")
    inputs = ART / "input_manifest.json"
    if inputs.exists():
        for path, digest in load_json(inputs)["files"].items():
            if file_sha256(Path(path)) != digest:
                raise ValueError(f"benchmark input changed: {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("freeze", "seal", "verify"))
    mode = parser.parse_args().mode
    if mode == "freeze":
        freeze()
        print("R3 review protocol/code frozen; historical deliveries verified unchanged")
        return
    verify()
    manifest = ART / "delivery_manifest.json"
    if mode == "seal":
        assert "168 passed" in (ART / "tests.log").read_text()
        assert load_json(ART / "common_benchmark.json")["contexts"] == 1536
        files = sorted(
            p
            for p in ROOT.rglob("*")
            if p.is_file()
            and p != manifest
            and p.suffix not in (".pyc", ".lock", ".log")
            and not any(x in ("__pycache__", ".pytest_cache", ".ruff_cache") for x in p.parts)
        )
        files.append(ART / "tests.log")
        put(
            manifest,
            {
                "status": "BASE_CONTRACT_REVIEWED_SCIENTIFIC_GAPS_EXPLICIT",
                "galaxy35_implemented": False,
                "galaxy4_advance_allowed": False,
                "files": {str(p.relative_to(ROOT)): file_sha256(p) for p in files},
            },
        )
    saved = load_json(manifest)
    for relative, digest in saved["files"].items():
        candidate = (ROOT / relative).resolve()
        assert candidate.is_relative_to(ROOT.resolve())
        if file_sha256(candidate) != digest:
            raise ValueError(f"R3 delivery changed: {relative}")
    print(
        {
            "status": saved["status"],
            "files_verified": len(saved["files"]),
            "manifest_sha256": file_sha256(manifest),
        }
    )


if __name__ == "__main__":
    main()
