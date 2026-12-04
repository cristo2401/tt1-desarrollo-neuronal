"""Mismo juego y datos exógenos para todos los gemelos de cada mundo."""
from functools import lru_cache
import numpy as np
from arena72 import play
from banks80 import array_hash,arrow_policy,preview,view
from cues_r3 import practice_input,sample
from motor82 import assess_groups,inputs,points
from vida81 import arrow_cue,arrow_features,exam,exams_inputs,train_arrows
from design_short import ALPHAS,express


@lru_cache(maxsize=128)
def deck_for(w,support):
    return inputs(w.address(),"soporte" if support else "practica",0,-1,0,4 if support else 48,w.rival)


def cue_for(w,e,support=False):
    if w.arrow:
        return arrow_cue(w.glyph(),"clara",w.rule,7 if support else 0,"soporte" if support else "practica",e//8)
    return deck_for(w,support)[1][e]


def interactions(w,e,models,cue,support=False):
    if not w.arrow:
        batch=deck_for(w,support)[0]
        return play(models,[w.rival]*len(models),[batch[e]]*len(models),record=True)[2]
    block=7 if support else 0
    if w.task not in ("una","dos"):
        return train_arrows(w.glyph(),block,e,w.rule,cue,models)
    a,u,v=practice_input(w.address(),w.pod,0,block,e)
    x=arrow_features(cue)[a]
    target=np.asarray(w.labels())[a]
    opponent=(v<.55).astype(np.int8)
    traces=[]
    for m in models:
        z,p=arrow_policy(m,x)
        act=sample(p,u)
        traces.append(dict(x=x,z=z,p=p,action=act,reward=(act==target).astype(np.int8)-opponent,
                           tag=np.full(len(a),m["tags"][0]),signature=np.array(cue)))
    return traces


def examine(w,cut,group):
    if not w.arrow:
        rows=assess_groups([group],[w.address()],[w.rival],"examen",0,cut,[0],8)
        for row in rows:
            row["score"]=float(points(row["margins"]))
        return rows
    if w.task not in ("una","dos"):
        return exam(w.glyph(),"clara",0,cut,w.rule,group)
    a,u,_,rivals,cues,indices=exams_inputs(w.glyph(),0,cut,w.rule,"clara")
    target=np.asarray(w.labels())[a]
    rows=[]
    for c in group:
        probs=np.stack([arrow_policy(preview(c,cue),arrow_features(cue))[1] for cue in cues])
        act=sample(probs[indices[:,None],a],u)
        hits=(act==target).sum(1)
        delta=hits[None,:]-rivals
        rows.append(dict(hits=hits.tolist(),score=float(100*(delta>0).mean()+50*(delta==0).mean()),
                         sha=array_hash(act.astype(np.uint8))))
    return rows


def choose(matrix):
    y=np.asarray(matrix,dtype=float)
    if y.shape not in ((2,2),(2,8)) or not np.isfinite(y).all():
        raise ValueError("soporte incompatible")
    by_map=(y[1]-y[0]).reshape(-1,2).mean(1)
    if by_map.mean()<=0:
        return 0.
    return 1. if by_map.mean()>=2 and (by_map>0).mean()>=.75 else .5


def support(w,g,packet):
    group=[express(g,w.birth(),packet,alpha) for alpha in (0.,1.)]
    tapes=[[],[]]
    scores=[[],[]]
    for e in range(8):
        cue=cue_for(w,e,True)
        traces=interactions(w,e,[view(c,cue) for c in group],cue,True)
        for j,tr in enumerate(traces):
            scores[j].append(int(tr["reward"].sum()))
            tapes[j].append(np.column_stack((tr["action"],tr["reward"])).astype("i1").tobytes().hex())
        if e==1:
            early=choose(scores)
    return dict(short=early,long=choose(scores),tapes=tapes,scores=scores)
