from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from neurodev_phase5sol1.snapshot import (
    RUNTIME_DEPENDENCY_MANIFEST,
    RUNTIME_DEPENDENCY_PATHS,
    RUNTIME_DEPENDENCY_SCHEMA,
    RUNTIME_PRIMITIVES_PATH,
    SNAPSHOT_DIRECTORIES,
    SNAPSHOT_ROOT_FILES,
    ProjectSnapshot,
    SnapshotError,
    build_project_snapshot,
    load_project_snapshot,
    verify_project_snapshot,
    write_project_snapshot,
)


def _project(tmp_path: Path) -> Path:
    root = tmp_path / "phase5_sol_1"
    for directory in SNAPSHOT_DIRECTORIES:
        (root / directory).mkdir(parents=True)
        (root / directory / f"{directory}.txt").write_text(directory, encoding="utf-8")
    for filename in SNAPSHOT_ROOT_FILES:
        (root / filename).write_text(filename, encoding="utf-8")
    dependencies = []
    for index, relative in enumerate(RUNTIME_DEPENDENCY_PATHS):
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(f"PINNED_{index} = True\n", encoding="utf-8")
        dependencies.append(
            {"path": relative, "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}
        )
    (root / RUNTIME_DEPENDENCY_MANIFEST).write_text(
        json.dumps({"schema": RUNTIME_DEPENDENCY_SCHEMA, "dependencies": dependencies}),
        encoding="utf-8",
    )
    return root


def _project_with_runtime_manifest(tmp_path: Path) -> tuple[Path, Path]:
    root = _project(tmp_path)
    dependency = root / RUNTIME_PRIMITIVES_PATH
    return root, dependency


def test_snapshot_is_deterministic_and_roundtrips(tmp_path: Path) -> None:
    root = _project(tmp_path)
    left = build_project_snapshot(root)
    right = build_project_snapshot(root)
    assert left == right
    assert ProjectSnapshot.from_dict(left.to_dict()) == left


def test_snapshot_detects_added_removed_and_changed_files(tmp_path: Path) -> None:
    root = _project(tmp_path)
    snapshot = build_project_snapshot(root)
    changed = root / "src" / "src.txt"
    changed.write_text("mutated", encoding="utf-8")
    with pytest.raises(SnapshotError, match="changed=.*src/src.txt"):
        verify_project_snapshot(root, snapshot)

    changed.write_text("src", encoding="utf-8")
    added = root / "tests" / "new.py"
    added.write_text("pass", encoding="utf-8")
    with pytest.raises(SnapshotError, match="added=.*tests/new.py"):
        verify_project_snapshot(root, snapshot)


def test_atomic_snapshot_excludes_itself_and_refuses_overwrite(tmp_path: Path) -> None:
    root = _project(tmp_path)
    output = root / "configs" / "freeze.json"
    snapshot = write_project_snapshot(root, output)
    assert snapshot.excluded_paths == ("configs/freeze.json",)
    assert load_project_snapshot(output) == snapshot
    verify_project_snapshot(root, snapshot)
    with pytest.raises(SnapshotError, match="refusing to overwrite"):
        write_project_snapshot(root, output)


def test_snapshot_rejects_tampering_and_symlinks(tmp_path: Path) -> None:
    root = _project(tmp_path)
    snapshot = build_project_snapshot(root)
    payload = snapshot.to_dict()
    payload["tree_sha256"] = "0" * 64
    with pytest.raises(SnapshotError, match="tree hash mismatch"):
        ProjectSnapshot.from_dict(payload)

    target = root / "README.md"
    (root / "docs" / "linked.md").symlink_to(target)
    with pytest.raises(SnapshotError, match="cannot contain symlinks"):
        build_project_snapshot(root)


def test_loaded_snapshot_requires_an_object(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
    with pytest.raises(SnapshotError, match="root must be an object"):
        load_project_snapshot(path)


def test_runtime_dependency_manifest_is_included_and_verified(tmp_path: Path) -> None:
    root, dependency = _project_with_runtime_manifest(tmp_path)
    snapshot = build_project_snapshot(root)

    assert RUNTIME_DEPENDENCY_MANIFEST in {record.path for record in snapshot.files}
    verify_project_snapshot(root, snapshot)
    dependency.write_text("PINNED = False\n", encoding="utf-8")
    with pytest.raises(SnapshotError, match="runtime dependency hash mismatch"):
        verify_project_snapshot(root, snapshot)


def test_runtime_dependency_manifest_rejects_arbitrary_path_and_hash_tamper(
    tmp_path: Path,
) -> None:
    root, _ = _project_with_runtime_manifest(tmp_path)
    manifest = root / RUNTIME_DEPENDENCY_MANIFEST
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["dependencies"][0]["path"] = "../../outside.py"
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(SnapshotError, match="order/path differs"):
        build_project_snapshot(root)

    payload["dependencies"][0]["path"] = RUNTIME_DEPENDENCY_PATHS[0]
    payload["dependencies"][0]["sha256"] = "0" * 64
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(SnapshotError, match="runtime dependency hash mismatch"):
        build_project_snapshot(root)


def test_runtime_dependency_rejects_symlink_components(tmp_path: Path) -> None:
    root, dependency = _project_with_runtime_manifest(tmp_path)
    real_dependency = dependency.with_name("real_primitives.py")
    real_dependency.write_bytes(dependency.read_bytes())
    dependency.unlink()
    dependency.symlink_to(real_dependency)

    with pytest.raises(SnapshotError, match="cannot contain symlinks"):
        build_project_snapshot(root)


def test_repository_runtime_manifest_matches_external_primitive() -> None:
    phase_root = Path(__file__).resolve().parents[1]
    snapshot = build_project_snapshot(
        phase_root,
        excluded_paths=("configs/project_snapshot_prerun_v1.json",),
    )

    assert RUNTIME_DEPENDENCY_MANIFEST in {record.path for record in snapshot.files}


def test_runtime_dependency_registry_rejects_missing_extra_and_reordered_entries(
    tmp_path: Path,
) -> None:
    root = _project(tmp_path)
    manifest = root / RUNTIME_DEPENDENCY_MANIFEST
    original = json.loads(manifest.read_text(encoding="utf-8"))

    missing = json.loads(json.dumps(original))
    missing["dependencies"].pop()
    manifest.write_text(json.dumps(missing), encoding="utf-8")
    with pytest.raises(SnapshotError, match="exact closed registry"):
        build_project_snapshot(root)

    extra = json.loads(json.dumps(original))
    extra["dependencies"].append(dict(extra["dependencies"][-1]))
    manifest.write_text(json.dumps(extra), encoding="utf-8")
    with pytest.raises(SnapshotError, match="exact closed registry"):
        build_project_snapshot(root)

    reordered = json.loads(json.dumps(original))
    reordered["dependencies"][0], reordered["dependencies"][1] = (
        reordered["dependencies"][1],
        reordered["dependencies"][0],
    )
    manifest.write_text(json.dumps(reordered), encoding="utf-8")
    with pytest.raises(SnapshotError, match="order/path differs"):
        build_project_snapshot(root)


def test_runtime_dependency_manifest_is_required(tmp_path: Path) -> None:
    root = _project(tmp_path)
    (root / RUNTIME_DEPENDENCY_MANIFEST).unlink()
    with pytest.raises(SnapshotError, match="manifest is required"):
        build_project_snapshot(root)


def test_repository_registry_pins_exact_transitive_import_files() -> None:
    phase_root = Path(__file__).resolve().parents[1]
    payload = json.loads((phase_root / RUNTIME_DEPENDENCY_MANIFEST).read_text(encoding="utf-8"))
    assert [item["path"] for item in payload["dependencies"]] == list(RUNTIME_DEPENDENCY_PATHS)
    for item in payload["dependencies"]:
        target = phase_root / item["path"]
        assert not target.is_symlink()
        assert hashlib.sha256(target.read_bytes()).hexdigest() == item["sha256"]
