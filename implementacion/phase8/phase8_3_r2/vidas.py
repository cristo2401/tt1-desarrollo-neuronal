"""Trayectorias con 96, 92 y 80 actualizaciones y ensayo factorial del adulto."""
from collections import Counter
from hashlib import sha256
import numpy as np
from base72 import digest,worker_lock
from banks80 import view
from birth80 import HORIZON,educate
from diseno81 import commit
from vidas_r4 import checkpoint
from design_short import ADULT,ALPHAS,CUTS,DELAYS,OUT,TASKS,World,adult_twins,express,inherit
from juegos import cue_for,examine,interactions,support


def finish_school(child,trace,step):
    cue=tuple(map(float,trace["signature"]))
    assert child.pending==cue and child.member.age==480+step and HORIZON==96
    child.cards.learn_cue(child.member,trace,cue)
    event=educate(child.member,trace,step+1)
    if step+1==HORIZON:
        child.member.fix_reference()
    child.pending=None
    return event


def simulate(w,g,cp,packet):
    waits=[d for d in DELAYS for _ in ALPHAS]
    group=[express(g,w.birth(),packet,a) for d in DELAYS for a in ALPHAS]
    changed=False
    if w.task=="rotadas":
        adults,changed=adult_twins(w,g,cp,packet)
        group.extend(adults)
        waits.extend([0]*len(adults))
    start=[digest(c.sealed()) for c in group]
    traces_hash=[sha256() for _ in group]
    events=[Counter() for _ in group]
    records=[]
    for e in range(97):
        if e in CUTS:
            records.append(examine(w,e,group))
        if e==96:
            break
        cue=cue_for(w,e)
        models=[]
        indices=[i for i,delay in enumerate(waits) if e>=delay]
        for i in indices:
            child=group[i]
            entry=child.begin_cue(cue)
            if entry:
                events[i]["entrada_"+entry["action"][0]]+=1
            models.append(view(child,cue))
        traces=interactions(w,e,models,cue)
        for i,tr in zip(indices,traces,strict=True):
            tr["signature"]=np.asarray(cue)
            child=group[i]
            source=child.member.body.heads[0].routes[int(tr["tag"][0])]
            events[i][f"partidas_rama_{source}"]+=1
            age=child.member.age
            school=i in (11,12)
            if school:
                event=finish_school(child,tr,e)
            else:
                event=child.finish(tr)
            if (school and e==3) or (not school and ((age+1<=HORIZON and age+1==4) or
                    (age+1>HORIZON and (age+1-4)%16==0))):
                events[i]["revisiones"]+=1
            if isinstance(event,dict) and "action" in event:
                events[i]["fin_"+event["action"][0]]+=1
            traces_hash[i].update(np.column_stack((tr["tag"],tr["action"],tr["reward"])).astype("<i2").tobytes())
    assert [c.member.age for c in group]==[96-d for d in waits[:9]]+([576]*4 if len(group)>9 else [])
    return dict(world=w.address(),start=start,records=records,events=[dict(z) for z in events],changed=changed,
                tapes=[t.hexdigest() for t in traces_hash],end=[c.sealed() for c in group])


def study(job):
    p,m,stamp=job
    folder=OUT/"vidas"/f"l{p:02d}"/m
    rows=[]
    with worker_lock(folder/"grupo.lock"):
        for s in (0,1):
            g,cp,packet=inherit(p,m,s)
            for rep in range(4):
                base=dict(registry=stamp,parent=digest(cp),genome=g.to_dict(),packet=packet.hex(),rep=rep,side=s)
                contract=digest([base,m,p])
                prefix=f"s{s}m{rep}"
                worlds=[World(p,s,rep,t) for t in TASKS]
                obs,prev=checkpoint(folder,prefix+"_soporte",contract,None,lambda:[support(w,g,packet) for w in worlds])
                for w in worlds:
                    _,prev=checkpoint(folder,prefix+"_"+w.task,contract,prev,lambda:simulate(w,g,cp,packet))
                rows.append(dict(**base,contract=contract,choices=[[v["short"],v["long"]] for v in obs],chain=prev))
        path=folder/"resumen.json"
        commit(path,dict(source=stamp,pod=p,method=m,rows=rows))
    return str(path.relative_to(OUT))
