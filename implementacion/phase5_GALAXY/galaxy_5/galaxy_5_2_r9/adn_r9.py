"""Public interface to the frozen R9 developmental decision, before phenotype training."""
from dataclasses import dataclass

import joblib
import numpy as np
import torch

from arena_r9 import ART,R8
from controller import METHODS,frame,decision
from experiment import sha
from metric_r9 import LOSSES,SEEDS
from neurodev_galaxy2.durability import load_checkpoint,load_json


@dataclass(frozen=True)
class Observations:
    task: int
    support: tuple
    memory: tuple


class DevelopmentController:
    def __init__(self,method,topology,threshold,prior,values,encoders):
        self.method,self.topology,self.threshold=method,topology,threshold
        self.prior,self.values,self.encoders=prior,values,encoders

    @classmethod
    def load(cls,method="direct",topology="dynamic"):
        selection=load_json(ART/"choice.json")
        if method=="metric":
            method=selection["metric"]
        if topology not in ("dynamic","fixed") or method not in ("direct","r8_menu",*METHODS):
            raise ValueError((method,topology))
        # Load only local, hash-verified tree bundles. The direct rule requires only the R8 prior.
        prior_path=R8/"artifacts/learners/controller.joblib"
        old_manifest=load_json(R8/"artifacts/learners/complete.json")["files"]
        if sha(prior_path)!=old_manifest[str(prior_path)]:
            raise ValueError("R8 controller hash mismatch")
        prior=joblib.load(prior_path)["trees"]
        values,encoders={},{}
        if method in METHODS:
            path=ART/"models"/"values.joblib"
            sealed=load_json(ART/"fit_seal.json")["files"]
            if sha(path)!=sealed[str(path)]:
                raise ValueError("R9 controller hash mismatch")
            values[method]=joblib.load(path)[method]
        if method in LOSSES:
            packed=[]
            for seed in SEEDS:
                p=ART/"meta"/f"{method}_{seed}.json"
                if sha(p)!=sealed[str(p)]:
                    raise ValueError("R9 encoder hash mismatch")
                st=load_checkpoint(p,device=torch.device("cpu"))["state"]
                packed.append(tuple(st[k].numpy() for k in ("0.weight","0.bias","2.weight","2.bias")))
            encoders[method]=packed
        return cls(method,topology,selection["settings"][topology][method]["h"],prior,values,encoders)

    def propose(self,organism,visit,task,support,memory):
        if organism.kind!=self.topology or organism.capacity not in (1,2):
            raise ValueError("R9 requires the calibrated topology and one or two resident slots")
        x,y=map(np.asarray,support)
        mx,my,tags=map(np.asarray,memory)
        if x.shape!=(16,8) or y.shape!=(16,) or not np.isin(y,(-1,1)).all():
            raise ValueError("support must contain 16 eight-component observations with signed labels")
        if mx.shape!=(len(my),8) or my.shape!=tags.shape or my.ndim!=1 or len(my)>48 or not np.isin(my,(-1,1)).all():
            raise ValueError("invalid replay")
        if not np.isfinite(x).all() or not np.isfinite(mx).all():
            raise ValueError("nonfinite observation")
        f=frame(organism,Observations(task,(x,y),(mx,my,tags)),visit,self.prior)
        i=decision(f,self.method,self.threshold,self.values,self.encoders)
        return f.actions[i]
