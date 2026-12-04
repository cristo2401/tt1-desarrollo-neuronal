"""Cuatro canales físicos de transmisión, con práctica independiente en dos reglas."""
from copy import deepcopy
from hashlib import sha256
import json
from diseno81 import World as ArrowWorld
import numpy as np
from arena72 import play
from base72 import digest,sha,worker_lock
from banks80 import view
from birth80 import Child
from design82 import CUTS
from design83 import OUT,VERSION,donor,key,rng
from development_r1 import physical
from diseno81 import commit
from motor82 import assess_groups,deck,inputs,points
from vida81 import arrow_cue,exam,train_arrows
from vidas_r4 import checkpoint

CHANNELS=("limpio","completo","selectivo","aleatorio")
TASKS=("familiar","flechas")


def packages(parent):
    heads=parent.member.body.heads
    ids=sorted(set(heads[0].live)|set(heads[0].cold))
    assert all(set(h.live)|set(h.cold)==set(ids) for h in heads)
    return [(i,np.column_stack([h.common+h.weights(i) for h in heads]).astype("<f8").tobytes()) for i in ids]


def implant(ch,data):
    w=np.frombuffer(data,dtype="<f8").reshape(8,2)
    assert len(data)==128 and ch.member.age==0
    for i,h in enumerate(ch.member.body.heads):
        h.live[0]=w[:,i].copy()
        h.check()
    return ch


def prepare(p,m,s):
    g,cp=donor(p,m,s)
    seed=key("nacer",p,s)
    chunks=packages(Child.rehydrate(cp))
    batch=deck(f"{VERSION}/desarrollo/{p}/{s}","calibracion",0,0,0,16)
    scored=[]
    for source,data in chunks:
        model=view(implant(Child(g,seed),data))
        margins=play([model]*len(batch),["recolector"]*len(batch),batch)
        scored.append(margins.astype(int).tolist())
    select=int(points(scored).argmax())
    rand=int(rng("paquete",p,s).integers(len(chunks)))
    clean=Child(g,seed)
    full=deepcopy(cp)
    full.update(genome=g.to_dict(),birth_seed=seed)
    full["phenotype"]["member"]["identity"]=str(seed)
    assert cp["phenotype"]["member"]["age"]==480
    whole=Child.rehydrate(full)
    group=[clean,whole,implant(Child(g,seed),chunks[select][1]),implant(Child(g,seed),chunks[rand][1])]
    assert all(c.genome.to_dict()==g.to_dict() for c in group)
    # Sólo se transmite el fenotipo del paquete completo. El genoma es común a los cuatro.
    full_bytes=len(json.dumps(cp["phenotype"],separators=(",",":"),sort_keys=True).encode())
    log=dict(parent=digest(cp),genome=g.to_dict(),scores=scored,ids=[i for i,b in chunks],selected=select,random=rand,
             packet_sha=[sha256(b).hexdigest() for i,b in chunks],bytes=[0,full_bytes,128,128],
             start=[digest(c.sealed()) for c in group],active=[physical(c.member)["active"] for c in group],
             stored=[physical(c.member)["total"] for c in group])
    return group,log


def trial(p,s,task,group):
    addr=f"{VERSION}/transmision/{p}/{s}/{task}"
    arrow=ArrowWorld(addr,p,"flechas",(2,),group[0].birth_seed)
    if task=="familiar":
        tickets,cues=inputs(addr,"practica",0,-1,0,48,"recolector")
    records=[]
    tape=sha256()
    for e in range(97):
        if e in CUTS:
            if task=="flechas":
                raw=exam(arrow,"clara",0,e,2,group)
            else:
                raw=assess_groups([group],[addr],["recolector"],"examen",0,e,[0],8)
                for r in raw:
                    r["score"]=float(points(r["margins"]))
            records.append(raw)
        if e==96:
            break
        cue=arrow_cue(arrow,"clara",2,0,"practica",e//8) if task=="flechas" else cues[e]
        for ch in group:
            ch.begin_cue(cue)
        models=[view(ch,cue) for ch in group]
        if task=="flechas":
            traces=train_arrows(arrow,0,e,2,cue,models)
        else:
            _,_,traces=play(models,["recolector"]*len(models),[tickets[e]]*len(models),record=True)
        for ch,tr in zip(group,traces,strict=True):
            tr["signature"]=np.array(cue)
            tape.update(np.column_stack((tr["action"],tr["reward"])).astype("<i2").tobytes())
            ch.finish(tr)
    assert [x.member.age for x in group]==[96,576,96,96]
    return dict(records=records,tape=tape.hexdigest(),end=[x.sealed() for x in group])


def run_channels(job):
    p,m,stamp=job
    folder=OUT/"canales"/f"l{p:02d}"/m
    with worker_lock(folder/"grupo.lock"):
        prev=None
        panels=[]
        for s in (0,1):
            start,log=prepare(p,m,s)
            panels.append(log)
            for task in TASKS:
                group=[Child.rehydrate(c.sealed()) for c in start]
                raw,prev=checkpoint(folder,f"s{s}_{task}",digest([stamp,log]),prev,lambda:trial(p,s,task,group))
                assert len(raw["records"])==len(CUTS)
        path=folder/"canales.json"
        commit(path,dict(registry=stamp,last=prev,parents=panels))
    return str(path.relative_to(OUT))
