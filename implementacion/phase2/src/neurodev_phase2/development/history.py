"""Snapshots versionados y verificables de arquitectura."""

from __future__ import annotations

import json
from pathlib import Path

from neurodev_phase2.development.identity import ArchitectureSnapshot


class ArchitectureHistoryStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def append(self, snapshot: ArchitectureSnapshot) -> Path:
        path = self.root / f"architecture_v{snapshot.architecture_version:03d}.json"
        if path.exists():
            raise FileExistsError(f"architecture version already exists: {path}")
        payload = snapshot.to_dict() | {"architecture_hash": snapshot.architecture_hash}
        path.write_text(
            json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        return path

    def verify(self, snapshot: ArchitectureSnapshot) -> bool:
        path = self.root / f"architecture_v{snapshot.architecture_version:03d}.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        return bool(payload["architecture_hash"] == snapshot.architecture_hash)
