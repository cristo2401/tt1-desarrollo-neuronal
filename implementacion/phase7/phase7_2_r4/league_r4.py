"""Physical league, causal siblings in development only, and an examiner outside the controller."""
from copy import deepcopy
import numpy as np
from access_r4 import Cards,apply,features,options,visible_cue
from cues_r3 import context,exam,profile,prof_hash,read_branch,anchor,train_matches
from design_r4 import (HORIZON,CUTS,ROLL,TASKS,CONFIGS,HELD,blockfile,keys,world,case,
                       receipt,sha,digest,read_group,write_group,load_json,save_json,worker_lock)
from development_r1 import proposal,physical
from league_r3 import newborn,educate
from integration_r2 import IntegratedController
from player_r2 import Member,observe
from policy_r4 import choice,frozen_config

def target_values(m,ctx):
    return profile(m,ctx).accuracy

def label_twins(panel,key,m,ctx,seen,t,b,e,menu,cue,trace,review,opponent):
    twins=[m.clone() for _ in menu]
    for twin,op in zip(twins,menu,strict=True):
        apply(twin,cue,op,trace,review)
    views=[profile(z,ctx) for z in twins]
    initial=np.stack([v.accuracy for v in views])
    # A disjoint practice stream addressed by decision. All siblings face the same frozen rival.
    stream=1000+128*b+e
    for j in range(ROLL):
        batch=train_matches(panel,[key]*len(twins),views,[opponent]*len(twins),stream,j,[t]*len(twins))
        for twin,tr in zip(twins,batch,strict=True):
            twin.practice(tr)
        views=[profile(z,ctx) for z in twins]
    end=np.stack([v.accuracy for v in views])
    di,df=initial-initial[0],end-end[0]
    others=[s for s in seen if s!=t]
    if not others:
        raise ValueError("el archivo apareció antes de tratar dos señales")
    return np.stack([di[:,t],df[:,t],di[:,others].mean(1),df[:,others].mean(1),
                     np.maximum(0.,-di[:,others].min(1))],axis=1).tolist()

def opportunity(split,key,m,cards,ctx,seen,t,b,e,cue,trace,review,peer,config,lineage):
    entry=trace is None
    x_old=[]
    legacy="reusar"
    if not entry:
        raw,_=observe(m,trace,review)
        x_old=raw.tolist()
        legacy=IntegratedController.load().choose(raw)
    menu=options(m,cue,legacy,review)
    archived=bool(m.body.heads[0].cold)
    sensors=[features(m,cards,cue,op,entry) for op in menu] if archived else []
    selected=choice(key[2],menu,sensors,legacy,entry,config,(split,key[0],key[3],m.age,entry))
    op=menu[selected]
    pre=profile(m,ctx)
    before=physical(m)
    labels=None
    if split in ("desarrollo","piloto") and archived:
        labels=label_twins(world(split),key,m,ctx,seen,t,b,e,menu,cue,trace,review,peer)
    apply(m,cue,op,trace,review)
    if op.kind in ("copia","explorar"):
        lineage[str(op.source)]=int(pre.sources[t]) if op.kind=="copia" else None
    cards.clean(m)
    post=profile(m,ctx)
    ev=dict(e=e,entry=entry,cue=list(cue),legacy=legacy,r3_sensors=x_old,menu=[o.record() for o in menu],
            x=sensors,selected=selected,choice=op.kind,before=before,after=physical(m),
            q0={TASKS[s]:float(pre.accuracy[s]) for s in seen},q1={TASKS[s]:float(post.accuracy[s]) for s in seen},
            src0={TASKS[s]:int(pre.sources[s]) for s in seen},src1={TASKS[s]:int(post.sources[s]) for s in seen})
    if labels is not None:
        ev["targets"]=labels
    return ev

def simulate(split,first,b,previous):
    panel=world(split)
    ks=keys(split,first)
    members=[];cards=[];contexts=[];rows=[];seen_set=[];ids=[]
    for idx,key in enumerate(ks):
        order=case(panel,key[0])["order"]
        prev=previous["rows"][idx] if previous is not None else None
        if prev and (prev["key"]!=list(key) or previous["block"]!=b-1):
            raise ValueError("identidad de liga incompatible")
        m=Member.restore(prev["member"]) if prev else newborn(panel,key)
        c=Cards(prev["cards"]) if prev else Cards()
        assert m.age==b*HORIZON
        seen=[TASKS.index(s) for s in dict.fromkeys(order[:b+1])]
        names=[TASKS[s] for s in seen]
        rows.append(dict(key=list(key),order="".join(order),task=order[b],block=b,curves={s:[] for s in names},
                         exams={s:[] for s in names},branches={},events=[],peers=[],
                         start=digest([m.snapshot(),c.snapshot()]),
                         anchors=deepcopy(prev["anchors"]) if prev else {},lineage=dict(prev["lineage"]) if prev else {},
                         fresh=[]))
        members.append(m);cards.append(c);contexts.append(context(panel,key[0]));seen_set.append(seen)
        ids.append(TASKS.index(order[b]))
    fresh=[newborn(panel,key) for key in ks] if b>=3 and split in HELD else []
    configs=[frozen_config() if split in HELD else (key[2] if key[2] in CONFIGS else "equilibrio") for key in ks]
    views=[profile(m,c) for m,c in zip(members,contexts,strict=True)]
    for cut in range(HORIZON+1):
        if cut<HORIZON:
            before_public=list(views)
            for i,(m,c,t,r) in enumerate(zip(members,cards,ids,rows,strict=True)):
                cue=visible_cue(contexts[i][1][t,0])
                if c.last!=cue:
                    ev=opportunity(split,ks[i],m,c,contexts[i],seen_set[i],t,b,cut,cue,None,None,
                                   before_public[i^1],configs[i],r["lineage"])
                    r["events"].append(ev)
                    views[i]=profile(m,contexts[i])
        for i,(m,v,t,r) in enumerate(zip(members,views,ids,rows,strict=True)):
            ctx=contexts[i];seen=seen_set[i]
            if cut==HORIZON:
                if b==0:
                    m.fix_reference()
                if TASKS[t] not in r["anchors"]:
                    r["anchors"][TASKS[t]]=anchor(m,v,t,b)
            for s in seen:
                name=TASKS[s]
                r["curves"][name].append(float(v.accuracy[s]))
                if cut in CUTS and split in HELD:
                    r["exams"][name].append(exam(panel,ks[i],v,b,cut,s))
                if cut in (0,HORIZON) and name in r["anchors"]:
                    r["branches"].setdefault(name,{})[str(cut)]=read_branch(m,v,ctx,s,r["anchors"][name],seen,r["lineage"])
        novice_views=[profile(z,contexts[i]) for i,z in enumerate(fresh)]
        for i,nv in enumerate(novice_views):
            rows[i]["fresh"].append(float(nv.accuracy[ids[i]]))
        if cut==HORIZON:
            break
        if cut%8==0:
            peers=[views[i^1] for i in range(len(views))]
            for r,v in zip(rows,peers,strict=True):
                r["peers"].append(prof_hash(v))
        traces=train_matches(panel,ks,views,peers,b,cut,ids)
        episode=cut+1
        for i,(m,c,tr,r) in enumerate(zip(members,cards,traces,rows,strict=True)):
            c.learn(m,tr)
            if b==0:
                educate(m,tr,episode)
            elif (episode-4)%16==0:
                review=proposal(m,tr)
                ev=opportunity(split,ks[i],m,c,contexts[i],seen_set[i],ids[i],b,episode,visible_cue(tr["x"][0]),
                               tr,review,peers[i],configs[i],r["lineage"])
                r["events"].append(ev)
            else:
                m.practice(tr)
        if fresh:
            for z,tr in zip(fresh,train_matches(panel,ks,novice_views,peers,b,cut,ids),strict=True):
                educate(z,tr,episode)
        views=[profile(m,c) for m,c in zip(members,contexts,strict=True)]
    for m,c,r in zip(members,cards,rows,strict=True):
        r["member"]=m.snapshot()
        r["cards"]=c.snapshot()
        r["end"]=digest([r["member"],r["cards"]])
    return dict(split=split,first=first,block=b,rows=rows)

def run_group(job):
    split,first=job
    prev=None;parent=None
    with worker_lock(blockfile(split,first,0).parent/"grupo.lock"):
        for b in range(5):
            path=blockfile(split,first,b)
            stamp=receipt(path)
            if stamp.exists():
                h=sha(path)
                if load_json(stamp)!=dict(split=split,first=first,block=b,parent=parent,sha256=h):
                    raise ValueError(f"cadena alterada: {path}")
                prev=None
            else:
                if b and prev is None:
                    prev=read_group(blockfile(split,first,b-1))
                prev=simulate(split,first,b,prev)
                write_group(path,prev)
                h=sha(path)
                save_json(stamp,dict(split=split,first=first,block=b,parent=parent,sha256=h),exclusive=True)
            parent=h
    return parent
