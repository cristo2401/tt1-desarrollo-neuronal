"""Congela código, protocolo y resultados finales de Phase 4.5 mediante SHA-256."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path

from neurodev_phase45.io import canonical_sha256, tree_sha256, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path("."))
    parser.add_argument("--campaign", type=Path, default=Path("artifacts/canonical"))
    args = parser.parse_args()
    project = args.project.resolve()
    campaign = (
        (project / args.campaign).resolve() if not args.campaign.is_absolute() else args.campaign
    )
    output = campaign / "analysis" / "final_freeze.json"
    if output.exists():
        raise FileExistsError("Phase 4.5 final freeze already exists")
    implementation = _implementation_files(project)
    results = _result_files(campaign, output)
    payload = {
        "schema_version": "4.5.0",
        "status": "FROZEN",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "scientific_status": "PARTIAL_POSITIVE_STRONG_IN_DOMAIN_MECHANISM",
        "gate": "P4_5_PASSED",
        "implementation_files": len(implementation),
        "implementation_sha256": tree_sha256(project, implementation),
        "result_files": len(results),
        "results_sha256": tree_sha256(project, results),
        "official_test_used": False,
        "validation_used_for_transfer": False,
        "post_freeze_selection_allowed": False,
    }
    payload["freeze_sha256"] = canonical_sha256(payload)
    write_json(output, payload)


def _implementation_files(project: Path) -> list[Path]:
    roots = (
        project / "src",
        project / "tests",
        project / "configs",
        project / "docs",
        project / "scripts",
    )
    files = [
        path
        for root in roots
        for path in root.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    ]
    return [project / "pyproject.toml", project / "README.md", *files]


def _result_files(campaign: Path, freeze: Path) -> list[Path]:
    return [
        path
        for path in campaign.rglob("*")
        if path.is_file() and path != freeze and not path.name.endswith(".tmp")
    ]


if __name__ == "__main__":
    main()
