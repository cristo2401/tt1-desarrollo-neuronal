from __future__ import annotations

import os
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from neurodev_galaxy2.contracts import canonical_sha256
from neurodev_galaxy2.durability import load_json, save_json
from neurodev_galaxy2.provenance import file_sha256
from neurodev_galaxy2.r2_api import CORE_WHEEL_ACTIVE

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts"
SCHEMA = "galaxy35-pairs-v1"


def settings():
    return {
        "schema": SCHEMA,
        "namespace": "GALAXY35_CAUSAL_20261015_V1",
        "pretrain_train_examples": 2048,
        "qualification_examples": 1024,
        "evaluation_examples": 1024,
        "adaptation_train_examples": 512,
        "pretrain_updates": 256,
        "pilot_updates": 512,
        "adaptation_updates": 256,
        "horizons": [64, 256, 512],
        "batch_size": 32,
        "learning_rate": 0.0007,
        "weight_decay": 0.00008,
        "gradient_clip": 3.0,
        "checkpoint_interval": 16,
        "curve_interval": 64,
        "width": 16,
        "blocks_per_layout": {"pilot": 4, "fit": 6, "calibration": 4, "reserved": 8},
        "pilot_mechanisms": {
            "SET": ["SET_COMPOSITION", "SET_EPISODIC"],
            "SEQUENCE": ["SEQUENCE_ROUTING", "SEQUENCE_EPISODIC"],
            "GRID": ["GRID_MULTISCALE", "GRID_EPISODIC"],
        },
        "max_workers": 12,
        "minimum_available_ram_gib": 12,
        "minimum_free_disk_gib": 30,
        "minimum_free_vram_gib": 6,
        "automatic_deployment_allowed": False,
    }


def initialize():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    if not CORE_WHEEL_ACTIVE:
        raise RuntimeError("certified core-only wheel is required")


def put(path, value):
    path = Path(path)
    if path.exists():
        if load_json(path) != value:
            raise ValueError(f"immutable record conflict: {path}")
    else:
        save_json(path, value, exclusive=True)
    return value


def capture_rng():
    state = np.random.get_state()
    return {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
        "python": random.getstate(),
        "numpy": (state[0], state[1].tolist(), state[2], state[3], state[4]),
    }


def restore_rng(saved):
    torch.set_rng_state(saved["torch"].cpu())
    if saved["cuda"]:
        torch.cuda.set_rng_state_all([x.cpu() for x in saved["cuda"]])
    random.setstate(saved["python"])
    n = saved["numpy"]
    np.random.set_state((n[0], np.array(n[1], dtype=np.uint32), n[2], n[3], n[4]))


def resource_guard(path, *, device="cpu"):
    ram = next(
        int(x.split()[1]) / 2**20
        for x in Path("/proc/meminfo").read_text().splitlines()
        if x.startswith("MemAvailable:")
    )
    if ram < settings()["minimum_available_ram_gib"]:
        raise RuntimeError("RAM reserve reached; resume later")
    if shutil.disk_usage(path).free / 2**30 < settings()["minimum_free_disk_gib"]:
        raise RuntimeError("disk reserve reached; resume later")
    if str(device).startswith("cuda"):
        free, _ = torch.cuda.mem_get_info(device)
        if free / 2**30 < settings()["minimum_free_vram_gib"]:
            raise RuntimeError("VRAM reserve reached; resume later")


def core_files():
    names = (
        "common.py",
        "runtime.py",
        "training.py",
        "catalog.py",
        "graph.py",
        "features.py",
        "experiment.py",
    )
    paths = [ROOT / "src/galaxy35" / name for name in names]
    g2 = ROOT.parent / "galaxy_2"
    paths += list((g2 / "src/neurodev_galaxy2").glob("*.py"))
    paths += [
        g2 / "revisions/r1_4_r2/galaxy2_r14/core.py",
        g2 / "revisions/r1_4_r2/galaxy2_r14/cli.py",
        g2 / "vendor/r2_core/neurodev_galaxy1_core-0.2.0-py3-none-any.whl",
        ROOT.parent / "galaxy_3/src/galaxy3/catalog.py",
        ROOT.parent / "galaxy_3/revisions/r3/src/galaxy3r3/service.py",
        ROOT / "PLAN.md",
        ROOT / "PROTOCOL.md",
        ROOT / "run.sh",
    ]
    return paths


def freeze(output, catalog, device):
    files = {str(p): file_sha256(p) for p in core_files()}
    payload = {
        "files": files,
        "settings": settings(),
        "catalog_hash": canonical_sha256(catalog),
        "device": device,
        "python": sys.version,
        "torch": str(torch.__version__),
        "environment": sys.prefix,
        "core_wheel": CORE_WHEEL_ACTIVE,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "stage": "pilot" if catalog["cohort"] == "pilot" else "data_collection",
    }
    return put(output / "freeze.json", payload)


def verify_freeze(output):
    manifest = load_json(output / "freeze.json")
    if manifest["settings"] != settings():
        raise ValueError("frozen settings changed")
    for path, digest in manifest["files"].items():
        if file_sha256(Path(path)) != digest:
            raise ValueError(f"frozen source changed: {path}")
    if canonical_sha256(load_json(output / "catalog.json")) != manifest["catalog_hash"]:
        raise ValueError("catalog changed")
    return manifest
