"""Diagnóstico posterior. La evidencia temprana se compara con el juez del otro mundo."""
import numpy as np
from base72 import load_json,sha
from design_r2 import read_group
from diseno81 import commit
from estadistica_r4 import interval
from diseno import METHODS,N,OUT,TASKS
from estadistica import compute
from diseno import ARMS,DELAY


def prefix_choice(values,maps):
    scores=np.array(values)[:,:2*maps]
    gaps=(scores[1]-scores[0]).reshape(maps,2).mean(1)
    if gaps.mean()<=0:
        return 0.
    return 1. if gaps.mean()>=2 and (gaps>0).mean()>=.75 else .5


def analyse_prefixes():
    result_source=sha(OUT/"resultados.json")
    path=OUT/"prefijos_exploratorios.json"
    if path.exists():
        r=load_json(path)
        assert r["result"]==result_source
        return r
    selected=[]
    held=[]
    for p in range(N):
        choices=[]
        scores=[]
        for m in METHODS:
            folder=OUT/"vidas"/f"l{p:02d}"/m
            for s in (0,1):
                for rep in (0,1):
                    prefix=f"s{s}m{rep}"
                    obs=read_group(folder/(prefix+"_soporte.json.gz"))
                    other=f"s{s}m{1-rep}"
                    trials=[]
                    for name in TASKS:
                        raw=read_group(folder/(other+"_"+name+".json.gz"))
                        trials.append(compute(raw,0.,1.)[[ARMS.index(n) for n in DELAY],3])
                    choices.append([[prefix_choice(row["returns"],k) for k in (1,2,3,4)] for row in obs])
                    scores.append(trials)
        selected.append(choices)
        held.append(scores)
    choices=np.asarray(selected)
    scores=np.asarray(held)
    indices=(2*choices).astype(int)
    utility=np.take_along_axis(scores,indices,axis=-1)
    table=[]
    for j in range(len(TASKS)):
        rows=[]
        for k in range(4):
            gap=(utility[:,:,j,k]-utility[:,:,j,-1]).mean(1)
            rows.append(dict(maps=k+1,agree=int((choices[:,:,j,k]==choices[:,:,j,-1]).sum()),
                             near_best=int((scores[:,:,j,:].max(-1)-utility[:,:,j,k]<=2).sum()),
                             delta=interval(gap),mean=float(utility[:,:,j,k].mean())))
        table.append(rows)
    r=dict(result=result_source,choices=choices.tolist(),other_world_scores=scores.tolist(),table=table)
    commit(path,r)
    return r
