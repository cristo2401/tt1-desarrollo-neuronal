"""Lectura adicional de cuerpos congelados motivada por la diferencia entre reglas."""
import numpy as np
from base72 import load_json,sha
from banks80 import arrow_policy,preview
from birth80 import Child
from canales83 import ArrowWorld,prepare
from cues_r3 import context
from design83 import METHODS,N,OUT,VERSION
from design_r2 import read_group
from diseno81 import commit
from estadistica_r4 import interval
from vida81 import arrow_cue,arrow_features


def glyphs(group,p,s):
    addr=f"{VERSION}/transmision/{p}/{s}/flechas"
    w=ArrowWorld(addr,p,"flechas",(2,),group[0].birth_seed)
    cue=arrow_cue(w,"clara",2,0,"sonda_congelada",0)
    labels=context(addr,p)[2][2]
    x=arrow_features(cue)
    rows=[]
    for child in group:
        _,probs=arrow_policy(preview(child,cue),x)
        entropy=-(probs*np.log2(np.maximum(probs,1e-300))).sum(1)
        rows.append([100*probs[np.arange(4),labels].mean(),entropy.mean(),100*probs.max(1).mean()])
    return rows


def diagnose():
    path=OUT/"diagnostico_adicional.json"
    regular=OUT/"resultados.json"
    if path.exists():
        result=load_json(path)
        assert result["source"]==sha(regular)
        return result
    data=np.asarray(load_json(regular)["channels"]).mean(1)
    contrasts=[]
    for t in (0,1):
        for i in (2,3):
            values=data[:,t,i,1]-data[:,t,0,1]
            contrasts.append(dict(**interval(values,.05/4),unit=values.tolist()))
    per_pod=[]
    for p in range(N):
        rows=[]
        for m in METHODS:
            for s in (0,1):
                children,_=prepare(p,m,s)
                raw=read_group(OUT/"canales"/f"l{p:02d}"/m/f"s{s}_flechas.json.gz")
                end=[Child.rehydrate(cp) for cp in raw["end"]]
                rows.append([glyphs(children,p,s),glyphs(end,p,s)])
        per_pod.append(np.mean(rows,axis=0).tolist())
    record=dict(source=sha(regular),contrasts=contrasts,probes=per_pod,
                fields=["probabilidad_correcta_pct","entropia_bits","probabilidad_maxima_pct"])
    commit(path,record)
    return record
