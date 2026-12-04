"""Content hashing and immutable upstream dependency verification."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from .contracts import JsonValue, as_json_mapping, canonical_sha256

DEPENDENCY_SCHEMA = "phase5-galaxy2-dependency-lock-v1"


def package_source_sha256() -> str:
    """Hash the complete executable GALAXY.2 Python package, excluding caches."""

    package = Path(__file__).resolve().parent
    paths = tuple(sorted(path.name for path in package.glob("*.py")))
    return tree_sha256(package, paths)


def verify_project_snapshot(path: Path, project_root: Path) -> dict[str, JsonValue]:
    """Verify the immutable pre-run surface before any scientific launcher starts."""

    payload = as_json_mapping(json.loads(path.read_text(encoding="utf-8")), "project snapshot")
    if payload.get("schema") != "phase5-galaxy2-project-snapshot-v1":
        raise ValueError("unexpected GALAXY.2 project snapshot schema")
    revision_value = payload.get("revision")
    if not isinstance(revision_value, str):
        raise TypeError("project snapshot revision must be a string")
    revision = revision_value
    allowed_statuses = {
        "GALAXY.2-R1.1": "FROZEN_R1_1_TECHNICALLY_VALIDATED_NOT_RUN",
        "GALAXY.2-R1.2-SEQUENTIAL": "FROZEN_R1_2_SEQUENTIAL_NOT_RUN",
    }
    if payload.get("status") != allowed_statuses.get(revision):
        raise ValueError("project snapshot is not a pre-run freeze")
    if payload.get("results_observed") is not False:
        raise ValueError("project snapshot already reports campaign results")
    expected_source = payload.get("galaxy2_source_tree_sha256")
    if expected_source != package_source_sha256():
        raise ValueError("GALAXY.2 source tree changed after the pre-run freeze")
    raw_files = payload.get("files")
    if not isinstance(raw_files, dict):
        raise TypeError("project snapshot files must be an object")
    verified_files: list[JsonValue] = []
    for relative, expected_hash in sorted(raw_files.items()):
        if not isinstance(relative, str) or not isinstance(expected_hash, str):
            raise TypeError("snapshot file entries must map strings to SHA-256 strings")
        relative_path = Path(relative)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValueError("snapshot paths must be safe and relative")
        observed = file_sha256(project_root / relative_path)
        if observed != expected_hash:
            raise ValueError(f"project file changed after freeze: {relative}")
        verified_files.append(relative)
    result: dict[str, JsonValue] = {
        "schema": "phase5-galaxy2-project-snapshot-audit-v1",
        "snapshot_file_sha256": file_sha256(path),
        "galaxy2_source_tree_sha256": expected_source,
        "verified_files": verified_files,
        "verified_file_count": len(verified_files),
        "results_observed": payload.get("results_observed"),
        "advance_allowed": False,
    }
    result["audit_sha256"] = canonical_sha256(result)
    return result


def file_sha256(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"dependency must be a regular non-symlink file: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_sha256(root: Path, relative_paths: Iterable[str]) -> str:
    digest = hashlib.sha256()
    observed = sorted(set(relative_paths))
    if not observed:
        raise ValueError("dependency tree cannot be empty")
    for relative in observed:
        if Path(relative).is_absolute() or ".." in Path(relative).parts:
            raise ValueError("dependency paths must be safe and relative")
        path = root / relative
        digest.update(relative.encode("utf-8"))
        digest.update(bytes.fromhex(file_sha256(path)))
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class DependencyLock:
    r2_version: str
    core_files: tuple[tuple[str, str], ...]
    core_tree_sha256: str
    certification_path: str
    certification_sha256: str
    wheel_path: str | None
    wheel_sha256: str | None
    schema: str = DEPENDENCY_SCHEMA

    def to_dict(self) -> dict[str, JsonValue]:
        return {
            "schema": self.schema,
            "r2_version": self.r2_version,
            "core_files": [{"path": path, "sha256": sha} for path, sha in self.core_files],
            "core_tree_sha256": self.core_tree_sha256,
            "certification_path": self.certification_path,
            "certification_sha256": self.certification_sha256,
            "wheel_path": self.wheel_path,
            "wheel_sha256": self.wheel_sha256,
        }

    @property
    def sha256(self) -> str:
        return canonical_sha256(self.to_dict())


def build_dependency_lock(galaxy1_root: Path, *, wheel: Path | None = None) -> DependencyLock:
    source_root = galaxy1_root / "src/neurodev_galaxy1/r2"
    paths = tuple(
        sorted(
            str(path.relative_to(galaxy1_root))
            for path in source_root.glob("*.py")
            if path.is_file() and not path.is_symlink()
        )
    )
    if not paths:
        raise FileNotFoundError("GALAXY.1-R2 source files were not found")
    certification = galaxy1_root / "artifacts/r2_certification/certification.json"
    _validate_r2_certification(certification)
    wheel_path: str | None = None
    wheel_hash: str | None = None
    if wheel is not None:
        wheel_path = os.path.relpath(wheel.resolve(), galaxy1_root.parent.resolve())
        wheel_hash = file_sha256(wheel)
    return DependencyLock(
        r2_version="0.2.0",
        core_files=tuple((path, file_sha256(galaxy1_root / path)) for path in paths),
        core_tree_sha256=tree_sha256(galaxy1_root, paths),
        certification_path=str(certification.relative_to(galaxy1_root)),
        certification_sha256=file_sha256(certification),
        wheel_path=wheel_path,
        wheel_sha256=wheel_hash,
    )


def load_dependency_lock(path: Path, galaxy1_root: Path) -> DependencyLock:
    raw = json.loads(path.read_text(encoding="utf-8"))
    payload = as_json_mapping(raw, "dependency lock")
    expected = {
        "schema",
        "r2_version",
        "core_files",
        "core_tree_sha256",
        "certification_path",
        "certification_sha256",
        "wheel_path",
        "wheel_sha256",
    }
    if set(payload) != expected or payload["schema"] != DEPENDENCY_SCHEMA:
        raise ValueError("invalid GALAXY.2 dependency lock schema")
    raw_files = payload["core_files"]
    if not isinstance(raw_files, list):
        raise TypeError("core_files must be a list")
    files: list[tuple[str, str]] = []
    for item in raw_files:
        entry = as_json_mapping(item, "core file")
        if set(entry) != {"path", "sha256"}:
            raise ValueError("invalid core file entry")
        relative = _string(entry["path"], "core file path")
        expected_sha = _string(entry["sha256"], "core file sha256")
        if file_sha256(galaxy1_root / relative) != expected_sha:
            raise ValueError(f"R2 dependency hash mismatch: {relative}")
        files.append((relative, expected_sha))
    if tree_sha256(galaxy1_root, (item[0] for item in files)) != payload["core_tree_sha256"]:
        raise ValueError("R2 dependency tree hash mismatch")
    certification_relative = _string(payload["certification_path"], "certification path")
    certification = galaxy1_root / certification_relative
    if file_sha256(certification) != payload["certification_sha256"]:
        raise ValueError("R2 certification hash mismatch")
    _validate_r2_certification(certification)
    wheel_path = payload["wheel_path"]
    wheel_sha = payload["wheel_sha256"]
    if (wheel_path is None) != (wheel_sha is None):
        raise ValueError("wheel path and hash must both be null or populated")
    lock = DependencyLock(
        r2_version=_string(payload["r2_version"], "R2 version"),
        core_files=tuple(files),
        core_tree_sha256=_string(payload["core_tree_sha256"], "core tree sha256"),
        certification_path=certification_relative,
        certification_sha256=_string(payload["certification_sha256"], "certification sha256"),
        wheel_path=None if wheel_path is None else _string(wheel_path, "wheel path"),
        wheel_sha256=None if wheel_sha is None else _string(wheel_sha, "wheel sha256"),
    )
    if wheel_path is not None:
        resolved_wheel = galaxy1_root.parent / _string(wheel_path, "wheel path")
        if file_sha256(resolved_wheel) != wheel_sha:
            raise ValueError("R2 core wheel hash mismatch")
    return lock


def _validate_r2_certification(path: Path) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise TypeError("R2 certification must be an object")
    encoded = json.dumps(payload, sort_keys=True)
    required = ("SUBSTRATE_VALIDATED_NOT_DISCOVERY", "100000", "50000")
    if not all(token in encoded for token in required):
        raise ValueError("R2 certification is incomplete or has the wrong status")


def _string(value: JsonValue, label: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a string")
    return value
