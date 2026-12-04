"""A deployable, eight-label developmental controller with a matched protection-effect option."""
from functools import lru_cache

import joblib
import numpy as np

from arena_r13 import ART
from development import acquire, menu
from experiment import sha
from neurodev_galaxy2.durability import load_json
from policy_r12 import Decision, DevelopmentController, values

CELLS = ("u_natural","u_enriched","j_natural","j_enriched")
PRIMARY = "j_enriched"
REFERENCES = ("r11","r12","strict","protect_r11")
ARMS = (*REFERENCES,*CELLS,"no_protect","other_form")
RATIOS = (0.,.08,.20)
FORMS = ("direct","paired")
KINDS = ("trees","neural")


def siblings(plans):
    originals = {p.action:i for i,p in enumerate(plans) if not p.protect}
    return np.asarray([originals[p.action] for p in plans],dtype=int)


def infer(head,x):
    return values(head["fit"],x)*head["scale"]


class TerminalController:
    def __init__(self,historic,models,choice=None):
        self.historic,self.acquisition = historic,historic.acquisition
        self.models,self.choice = models,choice

    @classmethod
    def load(cls,calibrated=True):
        fit,model = ART/"fit_seal.json",ART/"models"/"heads.joblib"
        if sha(model)!=load_json(fit)["files"][str(model)]:
            raise ValueError("R13 model integrity failure")
        cfg = None
        if calibrated:
            selection = ART/"selection.json"
            sealed = load_json(ART/"selection_seal.json")["files"]
            if sha(selection)!=sealed[str(selection)] or sha(fit)!=sealed[str(fit)]:
                raise ValueError("R13 calibration integrity failure")
            cfg = load_json(selection)["configuration"]
        return cls(DevelopmentController.load(),joblib.load(model),cfg)

    def advantages(self,frame,cell,kind,form):
        heads = self.models[cell][kind]
        score = infer(heads["direct"],frame.features)
        score[frame.legacy] = 0.
        if form=="paired":
            protected = np.array([p.protect for p in frame.plans])
            if protected.any():
                source = siblings(frame.plans)[protected]
                score[protected] = score[source]+infer(heads["pair"],frame.features[protected])
        elif form!="direct":
            raise ValueError(form)
        return score

    def choose(self,frame,method=PRIMARY,config=None):
        if method in REFERENCES:
            if method=="r12":
                return self.historic.choose(frame,"long")
            return {"r11":frame.legacy,"strict":frame.strict,"protect_r11":frame.guarded}[method]
        if method not in (*CELLS,"other_form","no_protect"):
            raise ValueError(method)
        c = self.choice if config is None else config
        if c is None:
            raise ValueError("calibrated configuration required")
        cell = method if method in CELLS else PRIMARY
        form = c["form"]
        if method=="other_form":
            form = "paired" if form=="direct" else "direct"
        scores = self.advantages(frame,cell,c["kind"],form)
        if method=="no_protect":
            scores[[p.protect for p in frame.plans]] = -np.inf
        best = int(np.argmax(scores))
        marginal = self.models[cell][c["kind"]]["direct"]["scale"]*.10*c["ratio"]
        return best if scores[best]>marginal else frame.legacy

    def propose(self,model,visit,task,memory,pool,request,method=PRIMARY):
        support = acquire(self.acquisition,model,visit,task,memory,pool,request)
        frame = menu(self.acquisition,model,visit,task,memory,support.presented(pool))
        return Decision(frame.plans[self.choose(frame,method)],support,frame.novel)


@lru_cache(maxsize=2)
def deployed(calibrated=True):
    return TerminalController.load(calibrated)
