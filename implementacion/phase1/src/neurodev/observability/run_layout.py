"""Creation of immutable run identity files and artifact directories."""

from __future__ import annotations

import json
import platform
import shlex
import socket
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from omegaconf import OmegaConf

from neurodev.core.specs import RunSpec


def _git_metadata(cwd: Path) -> tuple[str | None, bool | None]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=cwd,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
        return commit, dirty
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None, None


def _cuda_metadata() -> tuple[str | None, str | None]:
    if not torch.cuda.is_available():
        return None, None
    device_name = torch.cuda.get_device_name(0)
    driver_version = None
    try:
        driver_version = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.splitlines()[0]
    except (FileNotFoundError, subprocess.CalledProcessError, IndexError):
        pass
    return device_name, driver_version


@dataclass(frozen=True, slots=True)
class RunLayout:
    root: Path

    @property
    def manifest(self) -> Path:
        return self.root / "manifest.json"

    @property
    def resolved_config(self) -> Path:
        return self.root / "resolved_config.yaml"

    @property
    def events(self) -> Path:
        return self.root / "events.jsonl"

    @property
    def metrics(self) -> Path:
        return self.root / "metrics"

    @property
    def architectures(self) -> Path:
        return self.root / "architectures"

    @property
    def checkpoints(self) -> Path:
        return self.root / "checkpoints"

    @property
    def summary(self) -> Path:
        return self.root / "summary.json"

    @classmethod
    def create(cls, runs_dir: Path, run_id: str) -> RunLayout:
        root = runs_dir / run_id
        if root.exists():
            raise FileExistsError(f"run directory already exists: {root}")
        layout = cls(root=root)
        for directory in (root, layout.metrics, layout.architectures, layout.checkpoints):
            directory.mkdir(parents=True, exist_ok=False)
        return layout

    def write_identity(
        self,
        run_spec: RunSpec,
        resolved_config: dict[str, Any],
        *,
        project_dir: Path,
    ) -> None:
        if self.manifest.exists() or self.resolved_config.exists():
            raise FileExistsError("run identity files are immutable once written")
        git_commit, git_dirty = _git_metadata(project_dir)
        device_name, driver_version = _cuda_metadata()
        manifest = {
            "schema_version": run_spec.schema_version,
            "run_id": run_spec.run_id,
            "experiment_id": run_spec.experiment_id,
            "organism_id": run_spec.organism.organism_id,
            "created_at": __import__("datetime").datetime.now(
                __import__("datetime").UTC
            ).isoformat(),
            "command": shlex.join(run_spec.command),
            "git_commit": git_commit,
            "git_dirty": git_dirty,
            "config_hash": run_spec.config_hash,
            "dataset_hash": run_spec.task.dataset_hash,
            "split_hash": run_spec.task.split_hash,
            "architecture_hash_initial": run_spec.organism.architecture.architecture_hash,
            "seed_python": run_spec.seeds.python,
            "seed_numpy": run_spec.seeds.numpy,
            "seed_torch_cpu": run_spec.seeds.torch_cpu,
            "seed_torch_cuda": run_spec.seeds.torch_cuda,
            "seed_dataloader": run_spec.seeds.dataloader,
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "driver_version": driver_version,
            "device_name": device_name,
            "hostname": socket.gethostname(),
            "executable": sys.executable,
        }
        _write_json_atomic(self.manifest, manifest)
        _write_text_atomic(
            self.resolved_config,
            OmegaConf.to_yaml(
                OmegaConf.create(resolved_config), resolve=True, sort_keys=True
            ),
        )
        architecture = run_spec.organism.architecture
        architecture_path = self.architectures / f"{architecture.architecture_hash}.json"
        _write_json_atomic(architecture_path, architecture.to_dict())

    def write_summary(self, payload: dict[str, Any]) -> None:
        _write_json_atomic(self.summary, payload)


def _write_text_atomic(path: Path, content: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def _write_json_atomic(path: Path, payload: Any) -> None:
    _write_text_atomic(
        path,
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2, default=str) + "\n",
    )
