"""Local addresses and reproducible seeds for the integration and inheritance trials."""
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
PREV = ROOT.parent/"phase6_3"
sys.path.insert(0,str(PREV))
from base63 import npz
from neurodev_galaxy2.durability import derived_seed

OUT = ROOT/"artifacts"
PANELS = {"pilot":("64_piloto",),"confirm":("64_principal","64_replica"),"birth":("64_b5_principal","64_b5_replica")}

def rng(*keys):
    return np.random.default_rng(derived_seed("TT1/6.4",*keys))

def addr(group,p,i,ext=".json"):
    return OUT/group/f"{p}_{i:03}{ext}"
