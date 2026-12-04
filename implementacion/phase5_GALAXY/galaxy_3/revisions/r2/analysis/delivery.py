"""Seal and audit this development pilot without changing the historical gates."""

import argparse

from galaxy3r2.common import ART, ROOT, put, verify
from neurodev_galaxy2.durability import load_json
from neurodev_galaxy2.provenance import file_sha256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("seal", "verify"), default="verify", nargs="?")
    mode = parser.parse_args().mode
    verify()
    path = ART / "delivery_manifest.json"
    if mode == "seal":
        assert load_json(ART / "completed.json")["contexts"] == 3072
        assert load_json(ART / "analysis.json")["status"] == "PILOT_COMPLETE_EXPLORATORY_ONLY"
        assert "133 passed" in (ART / "test_final.log").read_text()
        files = sorted(
            p
            for p in ROOT.rglob("*")
            if p.is_file()
            and p != path
            and p.suffix not in (".lock", ".log", ".pyc")
            and not any(part in (".pytest_cache", ".ruff_cache", "__pycache__") for part in p.parts)
        )
        files += [ART / "test_final.log", ART / "predecessor_audit.log"]
        put(
            path,
            {
                "status": "COMPLETE_DEVELOPMENT_PILOT_NO_PHASE_ADVANCE",
                "contexts": 3072,
                "programs": 48,
                "lineages": 12,
                "tests_passed": 133,
                "automatic_deployment_allowed": False,
                "confirmed_improved_selector": False,
                "galaxy4_advance_allowed": False,
                "files": {str(p.relative_to(ROOT)): file_sha256(p) for p in files},
            },
        )
    value = load_json(path)
    for relative, digest in value["files"].items():
        candidate = (ROOT / relative).resolve()
        assert candidate.is_relative_to(ROOT.resolve())
        if file_sha256(candidate) != digest:
            raise ValueError(f"R2 delivery changed: {relative}")
    print(
        {
            "status": value["status"],
            "verified_files": len(value["files"]),
            "manifest_sha256": file_sha256(path),
        }
    )


if __name__ == "__main__":
    main()
