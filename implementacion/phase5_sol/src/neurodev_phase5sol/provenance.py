"""Procedencia mínima y verificable para ejecuciones de Phase 5-SOL."""

from __future__ import annotations

import hashlib
import os
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from neurodev_phase5sol.io import canonical_json_sha256, sha256_file

_TRACKED_SUFFIXES = {".json", ".md", ".py", ".sh", ".toml"}
_IGNORED_PARTS = {
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "__pycache__",
    "artifacts",
    "runs",
}


@dataclass(frozen=True, slots=True)
class SourceSnapshot:
    root: str
    files: dict[str, str]
    tree_sha256: str

    def to_dict(self) -> dict[str, object]:
        return {
            "root": self.root,
            "files": self.files,
            "tree_sha256": self.tree_sha256,
        }


def source_snapshot(root: Path) -> SourceSnapshot:
    """Hashea sólo fuentes/configuración; artefactos y caches no cambian el freeze."""

    resolved = root.resolve()
    files: dict[str, str] = {}
    for path in sorted(resolved.rglob("*")):
        relative = path.relative_to(resolved)
        if not path.is_file() or path.suffix not in _TRACKED_SUFFIXES:
            continue
        if any(part in _IGNORED_PARTS for part in relative.parts):
            continue
        files[relative.as_posix()] = sha256_file(path)
    if not files:
        raise ValueError("source snapshot cannot be empty")
    return SourceSnapshot(
        root=str(resolved),
        files=files,
        tree_sha256=canonical_json_sha256(files),
    )


def runtime_provenance(*, device: torch.device) -> dict[str, Any]:
    cuda_devices: list[dict[str, object]] = []
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            cuda_devices.append(
                {
                    "index": index,
                    "name": properties.name,
                    "capability": list(torch.cuda.get_device_capability(index)),
                    "total_memory_bytes": properties.total_memory,
                }
            )
    executable_digest = hashlib.sha256(sys.executable.encode("utf-8")).hexdigest()
    return {
        "schema": "phase5-sol-runtime-provenance-v1",
        "python": platform.python_version(),
        "python_executable_path_sha256": executable_digest,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "mamba_environment": os.environ.get("CONDA_DEFAULT_ENV", "UNKNOWN"),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "requested_device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),  # type: ignore[no-untyped-call]
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cuda_devices": cuda_devices,
    }
