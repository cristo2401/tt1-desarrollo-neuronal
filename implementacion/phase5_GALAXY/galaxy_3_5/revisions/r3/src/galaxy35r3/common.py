from __future__ import annotations

import contextlib
import time
from pathlib import Path

import torch
from galaxy35.common import capture_rng, restore_rng
from galaxy35r2.common import ART as PRIOR, verify_freeze as verify_prior
from neurodev_galaxy2.durability import load_json, save_json, worker_lock
from neurodev_galaxy2.provenance import file_sha256

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts"
SEEDS = (3511, 3512, 3513)
NAMES = ("D_MLP", "D_ATTN", "G_BASE", "G_MLP", "G_CNN")
EPOCHS = 120


def put(path, value):
    save_json(path, value)
    return value


def freeze():
    verify_prior()
    sources = [ROOT / "PROTOCOL.md", ROOT / "env.sh", ROOT / "run.sh"]
    sources += sorted((ROOT / "src/galaxy35r3").glob("*.py"))
    sources += sorted((ROOT / "tests").glob("*.py"))
    for manifest in ("data_freeze.json", "feature_freeze.json", "learning/freeze.json"):
        for name, digest in load_json(PRIOR / manifest)["files"].items():
            if file_sha256(Path(name)) != digest:
                raise ValueError(f"changed inherited source: {name}")
            sources.append(Path(name))
    sources += [PRIOR / "delivery_manifest.json", PRIOR / "learning/pools.json"]
    sources += [PRIOR / "learning/dataset.json"]
    pointer = load_json(PRIOR / "learning/dataset.json")
    sources += [PRIOR / "learning" / pointer["blob"]]
    for name in ("C1", "C4", "C10"):
        sources += [PRIOR / "learning" / f"{name}_fold{f}_seed{s}/result.json"
                    for f in range(3) for s in SEEDS]
    value = {"files": {str(p): file_sha256(p) for p in sorted(set(sources))},
             "new_fit_limit": 45, "epochs": EPOCHS, "seeds": list(SEEDS),
             "names": list(NAMES), "maximum_active_seconds": 7200,
             "reserve_opened": False, "historical_data_are_development": True}
    path = ART / "freeze.json"
    if path.exists():
        if load_json(path) != value:
            raise ValueError("R3 freeze mismatch; do not overwrite")
    else:
        save_json(path, value, exclusive=True)
    return value


def verify():
    value = load_json(ART / "freeze.json")
    for name, digest in value["files"].items():
        if file_sha256(Path(name)) != digest:
            raise ValueError(f"frozen file changed: {name}")
    return value


@contextlib.contextmanager
def session(seconds=7200):
    ART.mkdir(parents=True, exist_ok=True)
    with worker_lock(ART / ".campaign.lock"):
        path = ART / "sessions.json"
        ledger = load_json(path) if path.exists() else {"sessions": [], "active_seconds": 0.0}
        for row in ledger["sessions"]:
            if row["status"] == "RUNNING":
                ledger["active_seconds"] += row["reserved_seconds"]
                row["status"] = "INTERRUPTED_CHARGED_CONSERVATIVELY"
        remaining = min(seconds, 7200 - ledger["active_seconds"])
        if remaining <= 0:
            raise RuntimeError("campaign time budget exhausted")
        row = {"status": "RUNNING", "reserved_seconds": remaining}
        ledger["sessions"].append(row)
        put(path, ledger)
        begin = time.perf_counter()
        try:
            yield begin + remaining
        finally:
            row.update(status="FINISHED", seconds=time.perf_counter() - begin)
            ledger["active_seconds"] += row["seconds"]
            put(path, ledger)


def seed_everything(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
