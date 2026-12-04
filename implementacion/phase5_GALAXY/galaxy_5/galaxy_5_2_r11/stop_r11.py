"""Live stopping controller. The phenotype receives only the genuinely acquired support."""
from dataclasses import asdict, dataclass

import joblib
import numpy as np

from active_r10 import LabelOracle, coefficient_bank, observed_cells
from arena_r11 import ART, LABEL_COST, LEVELS
from decision_r11 import QuerySession
from experiment import sha
from learn_r11 import KINDS, predict
from neurodev_galaxy2.durability import load_json
from organism import Action, Organism, accuracy, fit_visit
from organism_r10 import ActiveDevelopmentController, score as accuracy_report

FIXED = ("fixed8","fixed12","fixed16")
ARMS = (*FIXED,"confidence","trees","neural","coverage8","coverage16","adaptive_coverage","yoked")


@dataclass
class Commitment:
    action: Action
    indices: list
    labels: list
    trace: list
    previews: int


class StoppingController:
    def __init__(self, acquisition, heads, config=None):
        self.acquisition, self.heads, self.config = acquisition,heads,config

    @classmethod
    def load(cls, calibrated=True):
        fit = ART/"fit_seal.json"
        model = ART/"models"/"stop.joblib"
        if sha(model)!=load_json(fit)["files"][str(model)]:
            raise ValueError("stopping model hash mismatch")
        config = None
        if calibrated:
            choice = ART/"selection.json"
            frozen = load_json(ART/"selection_seal.json")["files"]
            if sha(choice)!=frozen[str(choice)] or sha(fit)!=frozen[str(fit)]:
                raise ValueError("calibration hash mismatch")
            config = load_json(choice)
        return cls(ActiveDevelopmentController.load(),joblib.load(model),config)

    def propose(self, model, visit, task, memory, pool, request, method="selected", *, scale=None, query="learned"):
        if method=="selected":
            if self.config is None:
                raise ValueError("calibration required")
            method = self.config["candidate"]
        if method not in (*FIXED,"confidence",*KINDS):
            raise ValueError(method)
        if method in KINDS and scale is None:
            if self.config is None:
                raise ValueError("stopping threshold required")
            scale = self.config["scales"][method]
        session = QuerySession(self.acquisition,model,visit,task,memory,pool,request,query)
        trace = []
        limits = (int(method[5:]),) if method in FIXED else LEVELS
        for n in limits:
            session.advance(n)
            view = session.assess()
            gain = None
            done = method in FIXED or n==16 or len(session.actions)==1
            if not done:
                if method=="confidence":
                    done = view.simple_stop
                else:
                    gain = float(predict(self.heads[method][n],view.features)[0])
                    done = gain<=4*LABEL_COST*scale
            trace.append(dict(n=n,gain=gain,stop=bool(done),simple=view.simple_stop,
                              provisional=asdict(view.action),features=view.features.tolist()))
            if done:
                return Commitment(view.action,session.support.indices,session.support.labels,trace,4*session.assessments)
        raise RuntimeError("last budget must stop")


def trajectory(policy,events,capacity,method,*,scale=None,query="learned",schedule=None):
    m = Organism(capacity,"dynamic")
    stages = []
    for t,v in enumerate(events):
        e = v.stream
        oracle = LabelOracle(v.pool_y)
        actual = f"fixed{schedule[t]}" if schedule is not None else method
        r = policy.propose(m,t,e.task,e.memory,v.pool_x,oracle.request,actual,scale=scale,query=query)
        assert r.indices==oracle.ordered and len(r.indices) in LEVELS and r.action in m.actions()
        m.apply(r.action,e.task,t)
        fit_visit(m,e)
        m.check()
        stages.append(dict(task=e.task,action=asdict(r.action),indices=r.indices,labels=r.labels,
                           cells=len(np.unique(observed_cells(v.pool_x[r.indices]))),post=m.snapshot(),shadows={},
                           trace=r.trace,previews=r.previews))
    return dict(capacity=capacity,method=method,query=query,stages=stages)


def score(track,judge,identities,advisor=None):
    result = accuracy_report(track,judge,identities,advisor)
    before = Organism(track["capacity"],"dynamic")
    available = unnecessary = 0
    per_row = result["rows"]
    for s,r in zip(track["stages"],per_row,strict=True):
        r["labels"] = len(s["indices"])
        r["previews"] = s["previews"]
        option = None
        if advisor is not None and before.touched:
            task = s["task"]
            ax,ay = advisor[task]
            x,y = judge[task]
            weights = coefficient_bank(before)
            best = max(weights,key=lambda w:accuracy(ax[:,1]+ax@w,ay))
            option = accuracy(x[:,1]+x@best,y)
        eligible = option is not None and option>=.90
        r["available_before"] = option
        r["avoidable_growth"] = bool(eligible and r["built"])
        available += int(eligible)
        unnecessary += int(r["avoidable_growth"])
        before = Organism.restore(s["post"])
    z = result["metrics"]
    n = np.mean([r["labels"] for r in per_row])
    quality = .5*z["transfer"]+.4*z["retention"]+.1*z["acquire"]
    z.update(labels=n,savings=(16-n)/16,previews=np.mean([r["previews"] for r in per_row]),
             quality=quality,net=quality-LABEL_COST*n,avoidable=unnecessary/len(per_row),
             identified=available/len(per_row))
    return result
