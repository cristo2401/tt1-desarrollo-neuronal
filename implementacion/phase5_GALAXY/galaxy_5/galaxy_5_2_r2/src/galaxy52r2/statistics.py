import numpy as np
from .common import seed,settings

def interval(values,denominator,*,tag,confidence=.95):
    if not values or any(type(x) not in (int,np.int64,np.int32) for x in values):raise TypeError('integer counts required')
    a=np.asarray(values,dtype=np.float64)/denominator
    rng=np.random.default_rng(seed('bootstrap',tag))
    means=a[rng.integers(len(a),size=(settings()['bootstrap'],len(a)))].mean(1)
    tail=(1-confidence)/2
    return dict(mean=float(a.mean()),ci=[float(np.quantile(means,tail)),float(np.quantile(means,1-tail))],
                n=len(a),denominator=denominator,confidence=confidence)

def stratified(values,denominator,*,tag,confidence=1-.05/3):
    rng=np.random.default_rng(seed('stratified',tag));distributions=[];point=[]
    for layout in ('SET','GRID'):
        v=values[layout]
        if any(type(x) not in (int,np.int64,np.int32) for x in v):raise TypeError('integer counts required')
        a=np.asarray(v,dtype=np.float64)/denominator;point.append(float(a.mean()))
        distributions.append(a[rng.integers(len(a),size=(settings()['bootstrap'],len(a)))].mean(1))
    means=np.mean(distributions,0);tail=(1-confidence)/2
    return dict(mean=float(np.mean(point)),ci=[float(np.quantile(means,tail)),float(np.quantile(means,1-tail))],
                n=sum(len(v) for v in values.values()),confidence=confidence)
