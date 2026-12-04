"""Soporte observable, decisión de expresión y práctica en mundos públicos nuevos."""
from hashlib import sha256
import numpy as np
from arena72 import play
from banks80 import view
from base72 import digest,sha,worker_lock
from motor82 import inputs,assess_groups,points
from vida81 import arrow_cue,exam,train_arrows
from vidas_r4 import checkpoint
from diseno81 import commit
from diseno import CUTS,DELAY,OUT,PHYSICAL,TASKS,World,bodies,express,inherit


def choose(returns):
    y=np.asarray(returns,dtype=float)
    if y.shape!=(2,8) or not np.isfinite(y).all():
        raise ValueError("se requieren ocho retornos emparejados por política")
    delta=(y[1]-y[0]).reshape(4,2).mean(1)
    if delta.mean()<=0:
        return 0.
    return 1. if delta.mean()>=2 and (delta>0).sum()>=3 else .5


def support(w,genome,packet):
    group=[express(genome,w.birth(),packet,alpha) for alpha in (0.,1.)]
    addr=w.address()
    if w.arrow:
        aw=w.glyph()
        cue=arrow_cue(aw,"clara",w.rule,7,"soporte",0)
        models=[view(c,cue) for c in group]
    else:
        batch,cues=inputs(addr,"soporte",0,-1,0,4,w.rival)
    returns=[[],[]]
    tapes=[[],[]]
    for e in range(8):
        if w.arrow:
            traces=train_arrows(aw,7,e,w.rule,cue,models)
        else:
            _,_,traces=play([view(c,cues[e]) for c in group],[w.rival]*2,[batch[e]]*2,record=True)
        for j,tr in enumerate(traces):
            returns[j].append(int(tr["reward"].sum()))
            tapes[j].append(np.column_stack((tr["action"],tr["reward"])).astype("i1").tobytes().hex())
    return dict(returns=returns,tapes=tapes,alpha=choose(returns),address=addr)


def examine(w,e,group):
    if w.arrow:
        return exam(w.glyph(),"clara",0,e,w.rule,group)
    rows=assess_groups([group],[w.address()],[w.rival],"examen",0,e,[0],8)
    for r in rows:
        r["score"]=float(points(r["margins"]))
    return rows


def simulate(w,g,cp,packet):
    group=bodies(g,cp,packet,w)
    start=[digest(ch.sealed()) for ch in group]
    if w.arrow:
        aw=w.glyph()
    else:
        batch,cues=inputs(w.address(),"practica",0,-1,0,48,w.rival)
    records=[]
    tapes=[sha256() for _ in group]
    for e in range(97):
        if e in CUTS:
            records.append(examine(w,e,group))
        if e==96:
            break
        indices=range(len(group)-len(DELAY) if e<16 else len(group))
        cue=arrow_cue(aw,"clara",w.rule,0,"practica",e//8) if w.arrow else cues[e]
        for j in indices:
            group[j].begin_cue(cue)
        models=[view(group[j],cue) for j in indices]
        if w.arrow:
            traces=train_arrows(aw,0,e,w.rule,cue,models)
        else:
            _,_,traces=play(models,[w.rival]*len(models),[batch[e]]*len(models),record=True)
        for j,tr in zip(indices,traces,strict=True):
            tr["signature"]=np.asarray(cue)
            tapes[j].update(np.column_stack((tr["tag"],tr["action"],tr["reward"])).astype("<i2").tobytes())
            group[j].finish(tr)
    assert [c.member.age for c in group]==[96,96,576,576,576,576,96,80,80,80]
    return dict(address=w.address(),start=start,records=records,practice_sha=[v.hexdigest() for v in tapes],
                end=[c.sealed() for c in group])


def study(job):
    p,m,stamp=job
    folder=OUT/"vidas"/f"l{p:02d}"/m
    rows=[]
    with worker_lock(folder/"grupo.lock"):
        for s in (0,1):
            g,cp,packet=inherit(p,m,s)
            for rep in (0,1):
                worlds=[World(p,s,rep,task) for task in TASKS]
                base=dict(registry=stamp,parent=digest(cp),genome=g.to_dict(),packet=packet.hex(),rep=rep,side=s)
                contract=digest([base,m,p])
                prefix=f"s{s}m{rep}"
                obs,prev=checkpoint(folder,prefix+"_soporte",contract,None,
                                    lambda:[support(w,g,packet) for w in worlds])
                for idx,w in enumerate(worlds):
                    _,prev=checkpoint(folder,prefix+"_"+w.task,contract,prev,lambda:simulate(w,g,cp,packet))
                rows.append(dict(**base,alphas=[v["alpha"] for v in obs],contract=contract,chain=prev))
        path=folder/"resumen.json"
        commit(path,dict(registry=stamp,rows=rows,pod=p,method=m))
    return str(path.relative_to(OUT))
