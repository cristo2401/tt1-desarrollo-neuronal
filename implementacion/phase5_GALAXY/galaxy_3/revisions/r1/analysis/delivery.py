"""Seal or verify a completed local revision, including its non-training adapters."""

import argparse

from galaxy3r1.common import ART, ROOT, assert_freeze, put
from neurodev_galaxy2.durability import load_json
from neurodev_galaxy2.provenance import file_sha256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("seal", "verify"))
    mode = parser.parse_args().mode
    assert_freeze("implementation")
    assert_freeze("reserved")
    path = ART / "delivery_manifest.json"
    if mode == "seal":
        for cohort, count in (("development", 1152), ("calibration", 384), ("reserved", 768)):
            assert load_json(ART / cohort / "completed.json")["contexts"] == count
        assert "125 passed" in (ART / "test_results.log").read_text()
        files = sorted(
            p
            for p in ROOT.rglob("*")
            if p.is_file()
            and p != path
            and p.suffix not in (".lock", ".log", ".pyc")
            and not any(part in (".pytest_cache", ".ruff_cache", "__pycache__") for part in p.parts)
        )
        files += [ART / "test_results.log"]
        value = {
            "status": "COMPLETE_PRIMARY_GATE_NOT_PASSED",
            "tests_passed": 125,
            "new_contexts": 2304,
            "prior_revision_verified_unchanged": True,
            "automatic_deployment_allowed": False,
            "galaxy4_advance_allowed": False,
            "files": {str(p.relative_to(ROOT)): file_sha256(p) for p in files},
        }
        put(path, value)
    value = load_json(path)
    for relative, digest in value["files"].items():
        candidate = (ROOT / relative).resolve()
        assert candidate.is_relative_to(ROOT.resolve())
        if file_sha256(candidate) != digest:
            raise ValueError(f"delivery changed: {relative}")
    print(
        {
            "status": value["status"],
            "verified_files": len(value["files"]),
            "manifest_sha256": file_sha256(path),
        }
    )


if __name__ == "__main__":
    main()
