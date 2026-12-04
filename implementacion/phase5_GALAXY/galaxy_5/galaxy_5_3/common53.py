from pathlib import Path
from functools import lru_cache
import numpy as np
from neurodev_galaxy2.durability import derived_seed
from experiment import verify
from neurodev_galaxy2.durability import load_json

ROOT = Path(__file__).resolve().parent
ART = ROOT/"artifacts"
R13 = ROOT.parent/"galaxy_5_2_r13"
PROJECT = ROOT.parents[2]
PANELS = ("principal","replica")
STEPS = (0,1,2,4,8,12)
N = 24


def seed(*key):
    return derived_seed("GALAXY.5.3.1",*key)


def rng(*key):
    return np.random.default_rng(seed(*key))


def check(path):
    verify(load_json(path)["files"])


@lru_cache(maxsize=1)
def draws():
    return rng("paired 20000").integers(0,N,(20000,N))


def interval(values):
    a=np.asarray(values,float)
    if a.shape!=(N,) or not np.isfinite(a).all():
        raise ValueError("expected all 24 independent lives")
    return dict(mean=float(a.mean()),ci=np.quantile(a[draws()].mean(1),[.025,.975]).tolist())


def ratio(num,den):
    a,b=np.asarray(num),np.asarray(den)
    if b.sum()==0:
        return dict(mean=None,ci=None)
    x,y=a[draws()].sum(1),b[draws()].sum(1)
    return dict(mean=float(a.sum()/b.sum()),ci=np.quantile(x[y>0]/y[y>0],[.025,.975]).tolist())
