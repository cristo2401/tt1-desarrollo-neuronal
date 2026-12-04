"""Local experiment addresses and deterministic random streams."""
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "phase6_1"))
from base61 import npz
from neurodev_galaxy2.durability import derived_seed

OUT = ROOT / "artifacts"
PANELS = ("principal", "replica")
PILOT = "piloto"

def rng(*parts):
    return np.random.default_rng(derived_seed("TT1/6.2", *parts))

def unit(kind, panel, life, suffix=".json"):
    return OUT / kind / f"{panel}_{life:03}{suffix}"
