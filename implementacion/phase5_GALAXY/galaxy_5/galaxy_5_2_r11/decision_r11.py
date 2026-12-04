"""Native 8/12/16 structural decisions and a label-lazy interface to the R10 acquisition model."""
from dataclasses import dataclass

import numpy as np

from active_r10 import Committee, Support, coefficient_bank, predict_value
from adn_r9 import Observations
from arena_r11 import LEVELS
from controller import remembered, representatives
from organism import accuracy
from policy_r8 import charge, quality

FEATURES = ("labels", "visit", "capacity", "stored", "known_context", "cells", "available_cells",
            "unseen_pool_share", "mixed_cells", "perfect", "least_mistakes", "error_gap",
            "unseen_disagreement", "unseen_survivor_disagreement", "sensor_confidence", "support_balance",
            "new_branch", "cold_wake", "same_route", "support_accuracy", "support_quality",
            "preview_accuracy", "replay_change", "routes_at_stake", "mean_value_gap", "direct_override")


def validate_memory(memory):
    mx,my,tags = map(np.asarray,memory)
    if (my.ndim!=1 or mx.shape!=(len(my),8) or tags.shape!=my.shape or len(my)>48
            or not np.isin(my,(-1,1)).all() or not np.isfinite(mx).all()):
        raise ValueError("invalid replay")
    return mx,my,tags


def preview_rows(model, actions, visit, task, memory, x, y):
    """Preserve R8 column order, splitting the *actual* support into equal halves."""
    mx,my,tags = memory
    half = len(y)//2
    old_routes = [s for tag,s in model.routes.items() if tag!=task]
    rows = []
    for a in actions:
        v = model.clone()
        v.apply(a,task,visit)
        native = v.predict(task,x)
        immediate = quality(native,y)
        protect = quality(v.predict_tags(tags,mx),my) if len(my) else immediate
        v.update(task,x[:half],y[:half],mx,my,tags)
        after = v.predict(task,x[half:])
        fitted = quality(after,y[half:])
        retained = quality(v.predict_tags(tags,mx),my) if len(my) else fitted
        lost = sum(src is not None and v.routes.get(tag) is None for tag,src in model.routes.items() if tag!=task)
        idle = sum(s not in v.routes.values() for s in v.live)
        cost = charge(v,a)
        heuristic = .16*immediate+.34*fitted+.50*retained-cost
        rows.append([immediate,accuracy(native,y),fitted,accuracy(after,y[half:]),protect,retained,
                     retained-protect,fitted-immediate,cost,heuristic,visit/12,len(old_routes)/5,
                     old_routes.count(a.source)/5,old_routes.count(a.victim)/5,lost/5,idle/4,
                     len(v.live)/v.capacity,len(v.cold),v.capacity/4,float(task in model.routes),
                     float(a.source==model.routes.get(task)),min(13,visit-model.touched.get(a.source,-1))/12,
                     min(13,visit-model.touched.get(a.victim,-1))/12,float(a.op=="grow"),
                     float(a.op in ("wake","wake_reset")),float(a.op in ("reset","wake_reset")),
                     float(a.op=="reuse"),float(a.remove=="park"),float(a.remove=="prune"),
                     float(model.kind=="fixed"),float(model.kind=="noarchive")])
    z = np.asarray(rows)
    return np.column_stack((z,z-z.mean(axis=0)))


@dataclass
class Assessment:
    action: object
    features: np.ndarray
    simple_stop: bool


class QuerySession:
    def __init__(self, acquisition, model, visit, task, memory, pool, request, query="learned"):
        if model.kind!="dynamic" or model.capacity not in (1,2) or query not in ("learned","coverage"):
            raise ValueError("uncalibrated organism or acquisition rule")
        self.acquisition = acquisition
        self.model, self.visit, self.task = model,visit,task
        self.memory = validate_memory(memory)
        self.committee = Committee(pool,coefficient_bank(model),acquisition.encoders)
        self.query = query
        self.request = request
        self.support = Support([],[])
        obs = Observations(task,(np.empty((0,8)),np.empty(0)),self.memory)
        self.actions = representatives(model,obs,visit)[0]
        self.assessments = 0
        self.batches = 0

    def _next(self):
        s,c = self.support,self.committee
        if not s.indices:
            return [0,1,2,3]
        used = np.zeros(len(c.x),dtype=bool)
        used[s.indices] = True
        f,counts = c.evidence(s.indices,s.labels)
        utility = np.ones(len(c.x))
        if self.query=="learned" and c.count>=2:
            estimate = np.mean([predict_value(f,w) for w in self.acquisition.nets],axis=0)
            estimate -= estimate[~used].mean()
            utility = self.acquisition.exploration+np.clip(.5+estimate,.05,2)
        batch = []
        for _ in range(4):
            priority = np.where(used,-np.inf,utility/(1+counts[c.cells]))
            idx = int(priority.argmax())
            used[idx] = True
            counts[c.cells[idx]] += 1
            batch.append(idx)
        return batch

    def advance(self, n):
        if n not in LEVELS or len(self.support.indices)>n:
            raise ValueError("invalid stopping horizon")
        while len(self.support.indices)<n:
            ix = self._next()
            y = np.asarray(self.request(ix))
            if y.shape!=(4,) or not np.isin(y,(-1,1)).all():
                raise ValueError("four signed replies are required")
            self.support.indices.extend(ix)
            self.support.labels.extend(y.tolist())
            self.batches += 1

    def assess(self):
        s,c,m = self.support,self.committee,self.model
        n = len(s.indices)
        if n not in LEVELS:
            raise ValueError("incomplete support")
        self.assessments += 1
        x,y = s.presented(c.x)
        size = len(self.actions)
        padded = [self.actions[i%size] for i in range(4)]
        rows = preview_rows(m,padded,self.visit,self.task,self.memory,x,y)
        values = self.acquisition.final.prior.predict(rows)[:size]
        prior_choice = int(values.argmax())
        existing = [i for i,a in enumerate(self.actions) if remembered(m,a)]
        perfect = [i for i in existing if rows[i,1]==1.]
        index = max(perfect,key=lambda i:(rows[i,0],values[i])) if perfect else prior_choice
        a = self.actions[index]
        ix = np.asarray(s.indices)
        labels = np.asarray(s.labels)
        observed = c.cells[ix]
        counts = np.bincount(observed,minlength=8)
        covered = int((counts>0).sum())
        available = len(np.unique(c.cells))
        unseen = counts[c.cells]==0
        sums = np.bincount(observed,weights=labels,minlength=8)
        mixed = int(np.count_nonzero(np.abs(sums)!=counts))
        errors = np.count_nonzero((c.scores[ix]>0)!=(labels>0)[:,None],axis=0)
        ordered = sorted(errors.tolist())
        best_error = ordered[0] if ordered else n
        gap = (ordered[1] if len(ordered)>1 else n)-best_error
        def disagreement(scores):
            if scores.shape[1]<2 or not unseen.any():
                return 0.
            votes = scores[unseen]>0
            return float(np.mean(votes.any(1)!=votes.all(1)))
        survivors = c.scores[:,errors==best_error]
        row = rows[index]
        simple = (size==1 or mixed==0 and (covered==available or
                  (len(perfect)==1 and gap>=n/4 and covered>=6) or (best_error>=2 and covered>=7)))
        features = np.array([n/16,self.visit/12,m.capacity/2,c.count/3,float(self.task in m.routes),
                    covered/8,available/8,unseen.mean(),mixed/8,len(perfect)/3,best_error/n,gap/n,
                    disagreement(c.scores),disagreement(survivors),np.min(abs(c.x[ix,1:4]),axis=1).mean(),
                    np.mean(labels>0),float(a.op=="grow"),float(a.op=="wake"),row[20],row[1],row[0],
                    row[3],row[6],row[12]+row[13],values.max()-values.mean(),float(index!=prior_choice)])
        assert len(features)==len(FEATURES) and np.isfinite(features).all()
        return Assessment(a,features,bool(simple))
