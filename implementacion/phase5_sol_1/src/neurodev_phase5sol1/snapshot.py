"""Deterministic, fail-closed snapshots of the complete SOL.1 research surface.

Training artifacts must not depend on an unrecorded edit to code, tests, configuration,
operational scripts, or the scientific protocol.  This module hashes exactly those files
and deliberately excludes generated artifacts and caches.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Final, cast

SNAPSHOT_SCHEMA: Final = "phase5-sol1-project-snapshot-v1"
SNAPSHOT_DIRECTORIES: Final = ("src", "tests", "configs", "scripts", "docs")
SNAPSHOT_ROOT_FILES: Final = ("README.md", "pyproject.toml")
IGNORED_PARTS: Final = frozenset({"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"})
RUNTIME_DEPENDENCY_SCHEMA: Final = "phase5-sol1-runtime-dependencies-v1"
RUNTIME_DEPENDENCY_MANIFEST: Final = "configs/runtime_dependencies_v1.json"
RUNTIME_PACKAGE_INIT_PATH: Final = "../phase5_sol/src/neurodev_phase5sol/__init__.py"
RUNTIME_MODEL_PATH: Final = "../phase5_sol/src/neurodev_phase5sol/model.py"
RUNTIME_PRIMITIVES_PATH: Final = "../phase5_sol/src/neurodev_phase5sol/primitives.py"
RUNTIME_DEPENDENCY_PATHS: Final = (
    RUNTIME_PACKAGE_INIT_PATH,
    RUNTIME_MODEL_PATH,
    RUNTIME_PRIMITIVES_PATH,
)


class SnapshotError(ValueError):
    """The project surface or a stored snapshot violated the frozen contract."""


@dataclass(frozen=True, slots=True)
class SnapshotFile:
    path: str
    size_bytes: int
    sha256: str

    def __post_init__(self) -> None:
        _validate_relative_path(self.path)
        if self.size_bytes < 0:
            raise SnapshotError("snapshot file size cannot be negative")
        _validate_sha256(self.sha256, "file")

    def to_dict(self) -> dict[str, object]:
        return {
            "path": self.path,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
        }


@dataclass(frozen=True, slots=True)
class ProjectSnapshot:
    project: str
    excluded_paths: tuple[str, ...]
    files: tuple[SnapshotFile, ...]
    tree_sha256: str
    schema: str = SNAPSHOT_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != SNAPSHOT_SCHEMA:
            raise SnapshotError("unsupported project snapshot schema")
        if not self.project or "/" in self.project or "\\" in self.project:
            raise SnapshotError("snapshot project must be one path component")
        if tuple(sorted(set(self.excluded_paths))) != self.excluded_paths:
            raise SnapshotError("snapshot exclusions must be sorted and unique")
        for path in self.excluded_paths:
            _validate_relative_path(path)
        paths = tuple(record.path for record in self.files)
        if tuple(sorted(set(paths))) != paths:
            raise SnapshotError("snapshot files must be sorted and unique")
        if set(paths) & set(self.excluded_paths):
            raise SnapshotError("an excluded path cannot appear in the snapshot")
        if not self.files:
            raise SnapshotError("a project snapshot cannot be empty")
        _validate_sha256(self.tree_sha256, "tree")
        if self.tree_sha256 != _payload_sha256(self._payload_without_tree_hash()):
            raise SnapshotError("project snapshot tree hash mismatch")

    def _payload_without_tree_hash(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "project": self.project,
            "excluded_paths": list(self.excluded_paths),
            "files": [record.to_dict() for record in self.files],
        }

    def to_dict(self) -> dict[str, object]:
        return {**self._payload_without_tree_hash(), "tree_sha256": self.tree_sha256}

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> ProjectSnapshot:
        expected = {"schema", "project", "excluded_paths", "files", "tree_sha256"}
        if set(payload) != expected:
            raise SnapshotError("project snapshot keys mismatch")
        raw_exclusions = payload["excluded_paths"]
        raw_files = payload["files"]
        if not isinstance(raw_exclusions, list) or not all(
            isinstance(item, str) for item in raw_exclusions
        ):
            raise SnapshotError("snapshot exclusions must be a list of strings")
        if not isinstance(raw_files, list):
            raise SnapshotError("snapshot files must be a list")
        records: list[SnapshotFile] = []
        for item in raw_files:
            if not isinstance(item, Mapping) or set(item) != {"path", "size_bytes", "sha256"}:
                raise SnapshotError("invalid snapshot file record")
            path = item["path"]
            size = item["size_bytes"]
            digest = item["sha256"]
            if not isinstance(path, str) or not isinstance(digest, str):
                raise SnapshotError("snapshot file path/hash must be strings")
            if not isinstance(size, int) or isinstance(size, bool):
                raise SnapshotError("snapshot file size must be an integer")
            records.append(SnapshotFile(path, size, digest))
        schema = payload["schema"]
        project = payload["project"]
        tree_sha256 = payload["tree_sha256"]
        if not all(isinstance(item, str) for item in (schema, project, tree_sha256)):
            raise SnapshotError("snapshot schema/project/tree hash must be strings")
        return cls(
            schema=cast(str, schema),
            project=cast(str, project),
            excluded_paths=tuple(cast(list[str], raw_exclusions)),
            files=tuple(records),
            tree_sha256=cast(str, tree_sha256),
        )


def build_project_snapshot(
    project_root: Path,
    *,
    excluded_paths: Sequence[str] = (),
) -> ProjectSnapshot:
    """Hash the complete declared research surface under ``project_root``."""

    root = project_root.resolve(strict=True)
    if not root.is_dir():
        raise SnapshotError("project root must be a directory")
    _validate_runtime_dependencies(root)
    exclusions = tuple(sorted(set(excluded_paths)))
    for excluded_path in exclusions:
        _validate_relative_path(excluded_path)
    exclusion_set = set(exclusions)
    candidates: set[Path] = set()
    for directory_name in SNAPSHOT_DIRECTORIES:
        directory = root / directory_name
        if not directory.is_dir():
            raise SnapshotError(f"required snapshot directory is missing: {directory_name}")
        for candidate_path in directory.rglob("*"):
            if any(part in IGNORED_PARTS for part in candidate_path.relative_to(root).parts):
                continue
            if candidate_path.is_symlink():
                raise SnapshotError(f"snapshot surface cannot contain symlinks: {candidate_path}")
            if candidate_path.is_file():
                candidates.add(candidate_path)
    for filename in SNAPSHOT_ROOT_FILES:
        root_file = root / filename
        if not root_file.is_file() or root_file.is_symlink():
            raise SnapshotError(f"required snapshot root file is missing: {filename}")
        candidates.add(root_file)

    records: list[SnapshotFile] = []
    for candidate_path in sorted(candidates):
        relative = candidate_path.relative_to(root).as_posix()
        if relative in exclusion_set:
            continue
        records.append(
            SnapshotFile(
                path=relative,
                size_bytes=candidate_path.stat().st_size,
                sha256=_file_sha256(candidate_path),
            )
        )
    payload = {
        "schema": SNAPSHOT_SCHEMA,
        "project": root.name,
        "excluded_paths": list(exclusions),
        "files": [record.to_dict() for record in records],
    }
    return ProjectSnapshot(
        project=root.name,
        excluded_paths=exclusions,
        files=tuple(records),
        tree_sha256=_payload_sha256(payload),
    )


def verify_project_snapshot(project_root: Path, snapshot: ProjectSnapshot) -> None:
    """Fail if any included file was added, removed, or changed byte-for-byte."""

    observed = build_project_snapshot(
        project_root,
        excluded_paths=snapshot.excluded_paths,
    )
    if observed != snapshot:
        expected = {record.path: record for record in snapshot.files}
        actual = {record.path: record for record in observed.files}
        added = sorted(set(actual) - set(expected))
        removed = sorted(set(expected) - set(actual))
        changed = sorted(
            path for path in set(expected) & set(actual) if expected[path] != actual[path]
        )
        raise SnapshotError(
            f"project snapshot mismatch; added={added}, removed={removed}, changed={changed}"
        )


def write_project_snapshot(project_root: Path, output_path: Path) -> ProjectSnapshot:
    """Atomically publish a self-excluding snapshot and refuse every overwrite."""

    root = project_root.resolve(strict=True)
    output = output_path.resolve()
    try:
        relative_output = output.relative_to(root).as_posix()
    except ValueError as error:
        raise SnapshotError("snapshot output must be inside the project root") from error
    snapshot = build_project_snapshot(root, excluded_paths=(relative_output,))
    encoded = json.dumps(snapshot.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.", suffix=".tmp", dir=output.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, output)
        except FileExistsError as error:
            raise SnapshotError(f"refusing to overwrite project snapshot: {output}") from error
        directory_descriptor = os.open(
            output.parent,
            os.O_RDONLY | getattr(os, "O_DIRECTORY", 0),
        )
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    finally:
        temporary.unlink(missing_ok=True)
    return snapshot


def load_project_snapshot(path: Path) -> ProjectSnapshot:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise SnapshotError(f"cannot read project snapshot: {path}") from error
    if not isinstance(payload, Mapping):
        raise SnapshotError("project snapshot root must be an object")
    return ProjectSnapshot.from_dict(cast(Mapping[str, object], payload))


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _payload_sha256(payload: object) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validate_runtime_dependencies(project_root: Path) -> None:
    """Validate the exact transitive package-import surface outside this project."""

    manifest_path = project_root / RUNTIME_DEPENDENCY_MANIFEST
    if not manifest_path.exists():
        raise SnapshotError("runtime dependency manifest is required")
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise SnapshotError("runtime dependency manifest must be a regular non-symlink file")
    try:
        with manifest_path.open("r", encoding="utf-8") as handle:
            raw = json.load(handle, object_pairs_hook=_object_without_duplicates)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise SnapshotError(f"cannot read runtime dependency manifest: {error}") from error
    if not isinstance(raw, Mapping) or set(raw) != {"schema", "dependencies"}:
        raise SnapshotError("runtime dependency manifest keys mismatch")
    if raw["schema"] != RUNTIME_DEPENDENCY_SCHEMA:
        raise SnapshotError("unsupported runtime dependency manifest schema")
    dependencies = raw["dependencies"]
    if not isinstance(dependencies, list):
        raise SnapshotError("runtime dependencies must be a list")
    if len(dependencies) != len(RUNTIME_DEPENDENCY_PATHS):
        raise SnapshotError("runtime dependency list must contain the exact closed registry")

    repository_root = project_root.parent.resolve(strict=True)
    for index, (dependency, expected_relative_path) in enumerate(
        zip(dependencies, RUNTIME_DEPENDENCY_PATHS, strict=True)
    ):
        if not isinstance(dependency, Mapping) or set(dependency) != {"path", "sha256"}:
            raise SnapshotError("runtime dependency record keys mismatch")
        relative_path = dependency["path"]
        expected_sha256 = dependency["sha256"]
        if relative_path != expected_relative_path:
            raise SnapshotError(
                f"runtime dependency order/path differs from closed registry at index {index}"
            )
        if not isinstance(expected_sha256, str):
            raise SnapshotError("runtime dependency hash must be a string")
        _validate_sha256(expected_sha256, "runtime dependency")

        expected_target = repository_root / expected_relative_path.removeprefix("../")
        cursor = repository_root
        for component in expected_target.relative_to(repository_root).parts:
            cursor /= component
            if cursor.is_symlink():
                raise SnapshotError(f"runtime dependency path cannot contain symlinks: {cursor}")
        try:
            resolved_target = (project_root / expected_relative_path).resolve(strict=True)
        except OSError as error:
            raise SnapshotError("pinned runtime dependency is missing") from error
        try:
            resolved_target.relative_to(repository_root)
        except ValueError as error:
            raise SnapshotError(
                "runtime dependency resolves outside the repository root"
            ) from error
        if resolved_target != expected_target or not resolved_target.is_file():
            raise SnapshotError(
                "runtime dependency does not resolve to the registered regular file"
            )
        observed_sha256 = _file_sha256(resolved_target)
        if observed_sha256 != expected_sha256:
            raise SnapshotError(
                f"runtime dependency hash mismatch for {expected_relative_path}; "
                f"expected={expected_sha256}, observed={observed_sha256}"
            )


def _object_without_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise SnapshotError(f"duplicate runtime dependency manifest key: {key!r}")
        result[key] = value
    return result


def _validate_relative_path(value: str) -> None:
    path = PurePosixPath(value)
    if not value or path.is_absolute() or ".." in path.parts or path.as_posix() != value:
        raise SnapshotError(f"invalid relative snapshot path: {value!r}")


def _validate_sha256(value: str, name: str) -> None:
    if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        raise SnapshotError(f"{name} hash must be a lowercase SHA-256")
