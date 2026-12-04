"""Shared paths, role-addressed seeds and atomic array artifacts."""
import io
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

from neurodev_galaxy2.durability import derived_seed, fsync_directory

ROOT = Path(__file__).resolve().parent
SIX = ROOT.parent / "phase6_0"
sys.path.insert(0, str(SIX))
OUT = ROOT / "artifacts"
PANELS = ("principal", "replica")
BUDGETS = (8, 16, 32, 64, 128)


def rng(*keys):
    return np.random.default_rng(derived_seed("TT1/6.1", *keys))


def npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".pending_", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    os.replace(tmp, path)
    fsync_directory(path.parent)


def unit(group, panel, life, suffix=".json"):
    return OUT / group / f"{panel}_{life:03}{suffix}"
