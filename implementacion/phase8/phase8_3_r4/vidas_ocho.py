"""R4, R3 y R2 comparten mundos y conservan sus estados y costes propios."""
from copy import deepcopy
from hashlib import sha256

import numpy as np
from banks80 import view
from base72 import digest, worker_lock
from diseno81 import commit
from juegos import cue_for, examine, interactions
from vidas_progreso import frozen_pair, trace_bytes, update
from vidas_r4 import checkpoint
from diseno_ocho import CUTS, OUT, TASKS, World, decide, express, inherit, policies

WEIGHTS = (0,1,0,.5,1,0,1,0,1)
R4 = (5,6)
R3 = (7,8)


def held_pair(w, children):
    scores=[[],[]]
    tapes=[[],[]]
    for episode in (6,7):
        cue=cue_for(w,episode,True)
        traces=interactions(w,episode,[view(c,cue) for c in children],cue,True)
        for j,tr in enumerate(traces):
            scores[j].append(int(tr["reward"].sum()))
            tapes[j].append(trace_bytes(tr).hex())
    return dict(scores=scores,tapes=tapes)


def simulate(w, genome, packet):
    group=[express(genome,w.birth(),packet,weight) for weight in WEIGHTS]
    starts=[digest(c.sealed()) for c in group]
    hashes=[sha256() for c in group]
    frozen=frozen_pair(w,group[7:9])
    online=dict(scores=[[],[]],tapes=[[],[]])
    history=[]
    probes=[]
    for elapsed in range(97):
        if elapsed in CUTS:
            history.append(examine(w,elapsed,group))
        if elapsed==4:
            trained=[deepcopy(c.sealed()) for c in group[5:7]]
            held=held_pair(w,group[5:7])
            assert [digest(s) for s in trained]==[digest(c.sealed()) for c in group[5:7]]
        if elapsed==8:
            selection=decide(online["scores"],held["scores"])
            assert all(c.member.age==2 for c in group[5:7])
            assert [digest(s) for s in trained]==[digest(c.sealed()) for c in group[5:7]]
        if elapsed==12:
            reread=frozen_pair(w,group[7:9])
            decisions=policies(online["scores"],held["scores"],frozen["scores"],reread["scores"])
            assert decisions["r4"]==(8,selection)
        if elapsed==96:
            break
        ids=[0,1]
        if elapsed>=4:
            ids.extend((2,3,4))
        if elapsed>=8:
            ids.extend(R4)
        if elapsed>=16:
            ids.extend(R3)
        update(w,elapsed,group,ids,hashes)
        if elapsed in (1,3):
            episode=elapsed//2
            pair=update(w,episode,group,R4,hashes,support=True)
            for j,tape in enumerate(pair):
                online["tapes"][j].append(tape)
                rewards=np.frombuffer(bytes.fromhex(tape),np.int8)[1::2]
                online["scores"][j].append(int(rewards.sum()))
        if elapsed in (5,7,9,11):
            probes.append(update(w,2+(elapsed-5)//2,group,R3,hashes,support=True))
    ages=[c.member.age for c in group]
    assert ages==[96,96,92,92,92,90,90,84,84]
    # Lectura exclusiva del investigador tras completar las vidas y cerrar la decisión.
    diagnostic=held_pair(w,[express(genome,w.birth(),packet,a) for a in (0,1)])
    return dict(world=w.address(),birth=w.birth(),start=starts,reads=history,online=online,held=held,
                frozen=frozen,reread=reread,diagnostic=diagnostic,probes=probes,trained=trained,
                selection_at_8=selection,decisions=decisions,tapes=[z.hexdigest() for z in hashes],
                end=[c.sealed() for c in group])


def lot(job):
    p,method,stamp=job
    folder=OUT/"vidas"/f"l{p:02d}"/method
    rows=[]
    with worker_lock(folder/"grupo.lock"):
        for side in range(2):
            genome,parent,packet=inherit(p,method,side)
            for rep in range(4):
                meta=dict(pod=p,regime=method,side=side,rep=rep,registry=stamp,
                          parent=digest(parent),genome=genome.to_dict(),packet=packet.hex())
                contract=digest(meta)
                previous=None
                for name in TASKS:
                    w=World(p,side,rep,name)
                    _,previous=checkpoint(folder,f"s{side}m{rep}_{name}",contract,previous,
                                          lambda:simulate(w,genome,packet))
                rows.append(dict(**meta,chain=previous))
        path=folder/"resumen.json"
        commit(path,dict(source=stamp,cases=rows))
    return str(path.relative_to(OUT))
