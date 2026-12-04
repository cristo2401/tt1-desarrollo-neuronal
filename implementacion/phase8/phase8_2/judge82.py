"""Juez común de recién nacidos y juego cruzado controlado de adultos de ligas ajenas."""
from hashlib import sha256
from itertools import product

import numpy as np
from arena72 import freeze, play, ticket
from banks80 import view
from base72 import digest, load_json, sha, worker_lock
from birth80 import Child, genome_for
from design_r2 import read_group
from design82 import (EXTERIOR, METHODS, N, NODES, OUT, ROUNDS, SIZE, VERSION, World, home, judges,
                      outside_home, source)
from diseno81 import alleles, commit
from league82 import adversaries, cohort, history, model_mode, seal, workers_stage
from motor82 import Unit, assess_groups, inputs, recover, run_lives
from retorno_r4 import NoWake
from vidas_r4 import checkpoint

BASES=("reciente","sin_reactivar","tasa_fija")
ANCHORS=("fundador","lenta","congelado","copia")


def baseline(method):
    return method if method in BASES else "reciente"


def public_set(rep):
    return [source(judges()[name],"juez/"+name,-1,-1,-1,i) for i,name in enumerate(EXTERIOR[3*rep:3*rep+3])]


def judge_units(pod,method,g):
    groups=[]
    for s,r in product((0,1),range(2)):
        if method=="anclas":
            founder=genome_for("fundador")
            genes=[alleles(founder, -1. if name=="lenta" else 0.,0., f"82/ancla/{pod}/{s}/{name}",1,"CONTROL")
                   for name in ANCHORS]
            modes=["plastico","plastico","congelado","plastico"]
        else:
            genes=cohort(pod,method,g,s)
            modes=[model_mode(method)]*SIZE
        groups.append(Unit(World("juez_publico",pod,0,s,r),genes,modes,public_set(r)))
    return groups


def outside(job):
    pod,method,g,stamp=job
    dst=outside_home(pod,method,g)
    u=judge_units(pod,method,g)
    run_lives(dst,u,stamp)
    path=dst/"juicio.json"
    ref=sha(dst/"resumen.json")
    if path.exists():
        assert load_json(path)["lives"]==ref
        return path
    additional=[]
    if g==ROUNDS:
        body=read_group(dst/"b4.json.gz")
        groups=recover(u,body["rows"])
        starts=[digest(ch.sealed()) for group in groups for ch in group]
        for j in range(9):
            if j<3:
                rivals=[adversaries(pod,method,g,unit.world.side)[0][j] for unit in u]
            else:
                name=EXTERIOR[j-3]
                rivals=[source(judges()[name],"juez/"+name,-1,-1,-1,j) for unit in u]
            # Las nueve políticas encuentran los mismos mapas y sorteos en este contraste.
            records=assess_groups(groups,[unit.world.address() for unit in u],[r["model"] for r in rivals],
                                  "brecha",5,480,[0]*len(u),8)
            additional.append(dict(opponents=[r["id"] for r in rivals],records=records))
        assert starts==[digest(ch.sealed()) for group in groups for ch in group]
    commit(path,dict(lives=ref,generation=g,method=method,pod=pod,gap=additional))
    return path


def judge_all(stamp,workers):
    jobs=[(p,m,0,stamp) for p in range(N) for m in (*BASES,"anclas")]
    jobs.extend((p,m,ROUNDS,stamp) for p in range(N) for m in METHODS)
    return seal("juez",stamp,workers_stage(outside,jobs,workers,"juez"))


def node_bank(pod,side):
    result=[]
    cached={}
    for m,g in NODES:
        info=history(pod,m,g)["sides"][side]
        best=info["ranking"][0]
        name=(m,g)
        if name not in cached:
            cached[name]=read_group(home(pod,m,g)/"b4.json.gz")["rows"]
        cp=cached[name][side*4*SIZE+best]["checkpoint"]
        assert digest(freeze(Child.rehydrate(cp).member))==info["views"][best]["sha"]
        result.append((m,cp,info["views"][best]))
    return result


def adult(record):
    m,cp,_=record
    return (NoWake if m=="sin_reactivar" else Child).rehydrate(cp)


def score_duels(left,right,batch):
    margins, tapes=[],[]
    chunk=max(1,384//len(batch))
    for j in range(0,len(left),chunk):
        ll,rr=left[j:j+chunk],right[j:j+chunk]
        m,a=play([v for v in ll for _ in batch],[v for v in rr for _ in batch],list(batch)*len(ll),tape=True)
        margins.extend(m.reshape(len(ll),len(batch)).astype(int).tolist())
        tapes.extend([v.tobytes().hex() for v in a.reshape(len(ll),len(batch),-1)])
    return dict(margins=margins,tapes=tapes)


def cross_side(pair,side):
    pod_a,pod_b=pair,pair+N//2
    aa=node_bank(pod_a,side)
    bb=node_bank(pod_b,1-side)
    couples=list(product(range(len(NODES)),repeat=2))
    before_a=[aa[i][2]["model"] for i,j in couples]
    before_b=[bb[j][2]["model"] for i,j in couples]
    address=f"{VERSION}/juego_cruzado/{pair}/{side}"
    batch=[ticket(address,0,"examen",p,s) for p in range(16) for s in (0,1)]
    first=score_duels(before_a,before_b,batch)
    a=[adult(aa[i]) for i,j in couples]
    b=[adult(bb[j]) for i,j in couples]
    decks_a=[inputs(address,"adaptacion_A",0,0,0,8,v[2]["model"]) for v in bb]
    decks_b=[inputs(address,"adaptacion_B",0,0,0,8,v[2]["model"]) for v in aa]
    game_hash=sha256()
    for e in range(16):
        cues=[decks_a[j][1][e] for i,j in couples]+[decks_b[i][1][e] for i,j in couples]
        keys=[decks_a[j][0][e] for i,j in couples]+[decks_b[i][0][e] for i,j in couples]
        bodies=a+b
        for child,cue in zip(bodies,cues,strict=True):
            child.begin_cue(cue)
        _,tapes,traces=play([view(ch,cue) for ch,cue in zip(bodies,cues,strict=True)],before_b+before_a,keys,record=True)
        game_hash.update(tapes.tobytes())
        for ch,tr,cue in zip(bodies,traces,cues,strict=True):
            tr["signature"]=np.asarray(cue)
            ch.finish(tr)
    assert all(ch.member.age==496 for ch in a+b)
    views_a=[freeze(ch.member) for ch in a]
    views_b=[freeze(ch.member) for ch in b]
    after=score_duels(views_a,views_b,batch)
    return dict(pair=pair,side=side,nodes=NODES,starting=[[v[2]["id"] for v in bank] for bank in (aa,bb)],
                before=first,after=after,trained_views=[views_a,views_b],adaptation_sha=game_hash.hexdigest(),
                final=[digest(ch.sealed()) for ch in a+b])


def cross(job):
    pair,stamp=job
    folder=OUT/"cruces"/f"p{pair:02d}"
    path=folder/"resumen.json"
    with worker_lock(folder/"grupo.lock"):
        prev=None
        for s in (0,1):
            record,prev=checkpoint(folder,f"lado{s}",stamp,prev,lambda:cross_side(pair,s))
            assert (record["pair"],record["side"])==(pair,s)
        commit(path,dict(source=stamp,last=prev,pair=pair))
    return path


def cross_all(stamp,workers):
    return seal("cruces",stamp,workers_stage(cross,[(p,stamp) for p in range(N//2)],workers,"cruces"))
