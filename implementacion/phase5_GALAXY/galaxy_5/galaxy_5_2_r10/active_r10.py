"""Select observations using only the public pool, the organism, and labels already paid for."""
from dataclasses import dataclass

import numpy as np

from arena_r10 import LABELS, POOL
from metric_r9 import PROBES, describe, embedding

METHODS = ("uniform", "coverage", "direct_pair", "prototype", "learned", "placebo")
PRESENTATION = np.random.default_rng(104729).permutation(POOL)
FIELD_NAMES = ("coverage", "pool_fraction", "sensor_confidence", "prototype_disagreement",
               "direct_disagreement", "vote_uncertainty", "vote_range", "prototype_pair_confidence",
               "nearest_confidence", "prototype_gap", "direct_gap", "best_support_error",
               "committee_size", "labels_so_far", "positive_fraction", "cell_witness_error")


def observed_cells(x):
    return (x[:,1:4]>0).astype(int) @ np.array([1,2,4])


class LabelOracle:
    """Arena-side accounting. A policy receives only the request callback."""
    def __init__(self, labels):
        self._labels = np.asarray(labels).copy()
        if self._labels.shape != (POOL,) or not np.isin(self._labels, (-1,1)).all():
            raise ValueError("expected 64 signed labels")
        self.ordered = []

    def request(self, indices):
        ix = np.asarray(indices)
        if ix.ndim!=1 or ix.dtype.kind not in "iu" or not len(ix):
            raise ValueError("integer pool indices required")
        requested = self.ordered+ix.tolist()
        if len(requested)>LABELS or len(set(requested))!=len(requested) or min(ix)<0 or max(ix)>=POOL:
            raise ValueError("label budget, index or uniqueness violation")
        self.ordered = requested
        return self._labels[ix].copy()


def coefficient_bank(organism):
    sources = sorted(s for s, t in organism.touched.items() if t>=0)
    return [organism.common + organism.weights(s) for s in sources]


class Committee:
    """Every policy is charged four frozen branch evaluations per unlabelled entry."""
    def __init__(self, x, coefficients, encoders):
        self.x = np.asarray(x, dtype=float)
        if self.x.shape!=(POOL,8) or not np.isfinite(self.x).all() or len(coefficients)>3:
            raise ValueError("expected a finite pool and up to three available trained branches")
        self.count = len(coefficients)
        self.encoders = encoders
        weights = np.zeros((4,8))
        if self.count:
            weights[:self.count] = np.stack(coefficients)
        values = self.x[:,1,None] + self.x @ weights.T
        self.scores = values[:,:self.count]
        probe = PROBES[:,:,1,None]+PROBES @ weights.T
        probe = probe.transpose(2,0,1)
        signatures = np.concatenate((np.clip(probe,-1,1), np.full_like(probe,.5)),axis=2).astype(np.float32)
        self.centers = [embedding(signatures,w).mean(1) for w in self.encoders]
        self.cells = observed_cells(self.x)
        self.frequency = np.bincount(self.cells,minlength=8)[self.cells]/POOL

    def evidence(self, ix, y):
        ix, y = np.asarray(ix, dtype=int), np.asarray(y)
        query = describe(self.x[ix], y)
        counts = np.bincount(self.cells[ix],minlength=8)
        proto_values = np.mean([-np.square(embedding(query,w)-c).sum(-1)
                                for w,c in zip(self.encoders,self.centers,strict=True)],axis=0)[:self.count]
        features = np.zeros((POOL,len(FIELD_NAMES)),dtype=np.float32)
        features[:,0] = 1/(1+counts[self.cells])
        features[:,1] = self.frequency
        features[:,2] = np.min(np.abs(self.x[:,1:4]),axis=1)
        features[:,12:14] = (self.count/3, len(ix)/LABELS)
        if self.count:
            votes = self.scores>0
            mismatch = votes[ix]!=(y>0)[:,None]
            empirical = mismatch.mean(0) + .02*np.minimum((np.clip(self.scores[ix],-1,1)-y[:,None])**2, 4).mean(0)
            closest = np.argsort(-proto_values,kind="stable")
            direct = np.argsort(empirical,kind="stable")
            likelihood = np.exp(-4*(empirical-empirical.min()))
            mean_vote = votes @ (likelihood/likelihood.sum())
            features[:,5] = 4*mean_vote*(1-mean_vote)
            features[:,6] = np.clip(np.ptp(self.scores,axis=1)/2,0,1)
            features[:,8] = np.clip(np.abs(self.scores[:,closest[0]]),0,1)
            features[:,11] = mismatch[:,direct[0]].mean()
            features[:,14] = mean_vote
            mismatch_by_cell = np.bincount(self.cells[ix],weights=mismatch[:,direct[0]],minlength=8)
            features[:,15] = (mismatch_by_cell/np.maximum(counts,1))[self.cells]
            if self.count>=2:
                p, q = closest[:2]
                a, b = direct[:2]
                features[:,3] = votes[:,p]!=votes[:,q]
                features[:,4] = votes[:,a]!=votes[:,b]
                features[:,7] = np.clip(np.minimum(abs(self.scores[:,p]),abs(self.scores[:,q])),0,1)
                features[:,9] = np.clip(proto_values[p]-proto_values[q],0,2)/2
                features[:,10] = empirical[b]-empirical[a]
        return features, counts


@dataclass
class Support:
    indices: list
    labels: list

    def presented(self,x):
        # Keep the R8 eight/eight virtual training/validation split independent of query chronology.
        ordering = np.argsort(PRESENTATION[self.indices])
        return x[np.asarray(self.indices)[ordering]], np.asarray(self.labels)[ordering]


def predict_value(features, net):
    first, bias, last, offset = net
    return (np.tanh(features @ first.T + bias) @ last.T + offset).ravel()


def acquire(committee, request, method, nets, exploration=.5):
    if method not in METHODS or not nets:
        raise ValueError(method)
    start = list(range(4))
    initial = np.asarray(request(start))
    if initial.shape!=(4,) or not np.isin(initial,(-1,1)).all():
        raise ValueError("four signed replies required")
    chosen = Support(start, initial.tolist())
    while len(chosen.indices)<LABELS:
        f, counts = committee.evidence(chosen.indices, chosen.labels)
        estimate = np.mean([predict_value(f,net) for net in nets],axis=0)
        used = np.zeros(POOL,dtype=bool)
        used[chosen.indices] = True
        estimate -= estimate[~used].mean()
        utility = np.ones(POOL)
        if committee.count>=2:
            if method in ("prototype","placebo"):
                bonus = f[:,3]*(.7+.3*f[:,2])
                utility = .4+(np.roll(bonus,13) if method=="placebo" else bonus)
            elif method=="direct_pair":
                utility = .4+f[:,4]*(.7+.3*f[:,2])
            elif method=="learned":
                utility = exploration+np.clip(.5+estimate,.05,2)
        batch = []
        for _ in range(4):
            priorities = utility/(1+counts[committee.cells])
            if method=="uniform":
                priorities = np.ones(POOL)
            idx = int(np.argmax(np.where(used,-np.inf,priorities)))
            used[idx] = True
            counts[committee.cells[idx]] += 1
            batch.append(idx)
        labels = np.asarray(request(batch))
        if labels.shape!=(4,) or not np.isin(labels,(-1,1)).all():
            raise ValueError("four signed replies required")
        chosen.indices.extend(batch)
        chosen.labels.extend(labels.tolist())
    return chosen
