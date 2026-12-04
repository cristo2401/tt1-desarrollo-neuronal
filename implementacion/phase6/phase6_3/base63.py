"""Paths and independent random streams for the teacher-withdrawal experiment."""
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
PREV = ROOT.parent / "phase6_2"
sys.path.insert(0, str(PREV))
from base62 import npz
from neurodev_galaxy2.durability import derived_seed

OUT = ROOT / "artifacts"
PILOT = "63_piloto"
PANELS = ("63_principal", "63_replica")

def rng(*parts):
    return np.random.default_rng(derived_seed("TT1/6.3", *parts))

def unit(group, panel, life, ext=".json"):
    return OUT/group/f"{panel}_{life:03d}{ext}"
