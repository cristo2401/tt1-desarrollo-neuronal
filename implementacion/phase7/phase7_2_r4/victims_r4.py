"""Fresh leagues isolating victim assignment, plus same-checkpoint twins at each selected wake."""
from collections import Counter
import numpy as np
from access_r4 import Cards,apply,features,options,serving,visible_cue
from cues_r3 import context,profile,train_matches
from design_r4 import (ROOT,OUT,GROUP,HORIZON,ROLL,TASKS,case,seed,world,blockfile,digest,sha,
                       seal,verify,parallel,worker_lock,load_json,save_json,write_group,read_group,receipt)
from development_r1 import proposal
from integration_r2 import IntegratedController
from league_r3 import newborn,educate
from league_r4 import label_twins
from player_r2 import Member,observe
from policy_r4 import choice,frozen_config

PANELS=("victimas_principal","victimas_replica")
ARMS=("aprendida","uniforme","responde")
N=128

def intervene(panel,k,m,cards,ctx,seen,t,b,e,cue,trace,review,peer):
    entry=trace is None
    legacy="reusar" if entry else IntegratedController.load().choose(observe(m,trace,review)[0])
    menu=options(m,cue,legacy,review)
    if not m.body.heads[0].cold:
        ch=next(j for j,o in enumerate(menu) if o.kind==legacy)
    else:
        x=[features(m,cards,cue,o,entry) for o in menu]
        ch=choice("selectivo",menu,x,legacy,entry,frozen_config())
    op=menu[ch]
    if op.kind!="reactivar":
        apply(m,cue,op,trace,review)
        cards.clean(m)
        return None
    eligible=[o for o in menu if o.kind=="reactivar"]
    assert len(eligible)==2
    src=serving(m,cue)[1]
    respond=next(o for o in eligible if o.victim==src)
    pick=op
    if k[2]=="uniforme":
        pick=eligible[seed(panel,k[0],k[3],m.age,entry,"victima-uniforme")%len(eligible)]
    if k[2]=="responde":
        pick=respond
    pre=profile(m,ctx)
    record=dict(e=e,learned=op.record(),picked=pick.record(),responded=respond.record())
    if k[2]=="aprendida":
        alternative=next(o for o in eligible if o!=op)
        vals=label_twins(panel,k,m,ctx,seen,t,b,e,[menu[0],op,alternative],cue,trace,review,peer)
        diff=np.asarray(vals[1])-vals[2]
        record.update(twin=diff.tolist(),skills=len(seen),alternative=alternative.record(),
                      all_now=float((diff[0]+(len(seen)-1)*diff[2])/len(seen)),
                      all_8=float((diff[1]+(len(seen)-1)*diff[3])/len(seen)))
    apply(m,cue,pick,trace,review)
    cards.clean(m)
    post=profile(m,ctx)
    record["change"]=(post.accuracy-pre.accuracy).tolist()
    return record

def simulate(split,first,b,prev):
    panel=world(split)
    ks=[(i,2,a,j) for i in range(first,first+GROUP) for a in ARMS for j in (0,1)]
    ms=[];cs=[];rows=[];ids=[];ctxs=[];history=[]
    for ix,k in enumerate(ks):
        old=prev["rows"][ix] if prev else None
        if old:
            assert old["key"]==list(k)
        m=Member.restore(old["member"]) if old else newborn(panel,k)
        c=Cards(old["cards"]) if old else Cards()
        order=case(panel,k[0])["order"];t=TASKS.index(order[b])
        ids.append(t);history.append([TASKS.index(v) for v in dict.fromkeys(order[:b+1])])
        ms.append(m);cs.append(c);ctxs.append(context(panel,k[0]))
        rows.append(dict(key=list(k),task=order[b],start=digest([m.snapshot(),c.snapshot()]),wakes=[]))
        assert m.age==b*HORIZON
    views=[profile(m,ctx) for m,ctx in zip(ms,ctxs,strict=True)]
    for e in range(HORIZON):
        prevs=list(views)
        for j,(m,c,r,k) in enumerate(zip(ms,cs,rows,ks,strict=True)):
            t=ids[j];cue=visible_cue(ctxs[j][1][t,0])
            if c.last!=cue:
                w=intervene(panel,k,m,c,ctxs[j],history[j],t,b,e,cue,None,None,prevs[j^1])
                if w:
                    r["wakes"].append(w)
                views[j]=profile(m,ctxs[j])
                others=[v for v in history[j] if v!=t]
                r["zero"]=float(views[j].accuracy[t])
                r["other_jump"]=float((views[j].accuracy[others]-prevs[j].accuracy[others]).mean()) if others else 0.
        if e%8==0:
            peers=[views[j^1] for j in range(len(views))]
        traces=train_matches(panel,ks,views,peers,b,e,ids)
        for j,(k,m,c,r,tr) in enumerate(zip(ks,ms,cs,rows,traces,strict=True)):
            c.learn(m,tr)
            if b==0:
                educate(m,tr,e+1)
            elif (e+1-4)%16==0:
                rev=proposal(m,tr)
                w=intervene(panel,k,m,c,ctxs[j],history[j],ids[j],b,e+1,visible_cue(tr["x"][0]),tr,rev,peers[j])
                if w:
                    r["wakes"].append(w)
            else:
                m.practice(tr)
        views=[profile(m,ctx) for m,ctx in zip(ms,ctxs,strict=True)]
    for m,c,r,v in zip(ms,cs,rows,views,strict=True):
        if b==0:
            m.fix_reference()
        r["q"]=v.accuracy.tolist()
        r["member"]=m.snapshot();r["cards"]=c.snapshot()
        r["end"]=digest([r["member"],r["cards"]])
    return dict(split=split,first=first,block=b,rows=rows)

def run_group(job):
    split,first=job;prev=None;parent=None
    with worker_lock(blockfile(split,first,0).parent/"grupo.lock"):
        for b in range(5):
            path=blockfile(split,first,b);stamp=receipt(path)
            if stamp.exists():
                h=sha(path)
                assert load_json(stamp)==dict(split=split,first=first,block=b,parent=parent,sha256=h)
                prev=None
            else:
                if b and prev is None:
                    prev=read_group(blockfile(split,first,b-1))
                prev=simulate(split,first,b,prev)
                write_group(path,prev);h=sha(path)
                save_json(stamp,dict(split=split,first=first,block=b,parent=parent,sha256=h),exclusive=True)
            parent=h
    return parent

def summarize(split):
    from endpoints_r3 import interval_ratio
    draws=np.random.default_rng(seed("intervalos-victimas",split)).integers(N,size=(10000,N))
    def metric(rows,fn):
        num=np.zeros(N);den=np.zeros(N)
        for r in rows:
            num[r["i"]]+=fn(r);den[r["i"]]+=1
        return interval_ratio(num,den,draws)
    outcomes={a:[] for a in ARMS};wakes={a:[] for a in ARMS}
    for first in range(0,N,GROUP):
        groups=[read_group(blockfile(split,first,b)) for b in range(5)]
        for idx,end in enumerate(groups[-1]["rows"]):
            i,_,a,j=end["key"]
            assert end["member"]["age"]==480
            bs=[g["rows"][idx] for g in groups]
            outcomes[a].append(dict(i=i,j=j,final=float(np.mean(end["q"])),zero=float(np.mean([r["zero"] for r in bs[3:]])),
                                    others=float(np.mean([r["other_jump"] for r in bs[3:]]))))
            wakes[a].extend(dict(i=i,**ev) for r in bs for ev in r["wakes"])
    summary={};pair={}
    for a in ARMS:
        summary[a]={k:metric(outcomes[a],lambda r:r[k]) for k in ("zero","final","others")}
        summary[a].update(wakes=len(wakes[a]),different=sum(r["picked"]!=r["learned"] for r in wakes[a]),
                          differs_current=sum(r["picked"]!=r["responded"] for r in wakes[a]))
        if a!="aprendida":
            contrasts=[dict(i=d["i"],d=d,c=c) for d,c in zip(outcomes["aprendida"],outcomes[a],strict=True)]
            pair[a]={k:metric(contrasts,lambda r:r["d"][k]-r["c"][k]) for k in ("final","zero","others")}
    w=wakes["aprendida"]
    twins={name:metric(w,lambda r:r["twin"][j]) for j,name in enumerate(("target0","target8","other0","other8","worst_harm"))}
    twins.update(n=len(w),all_now=metric(w,lambda r:r["all_now"]),all_8=metric(w,lambda r:r["all_8"]))
    return dict(arms=summary,paired=pair,twins=twins)

def campaign(workers=16):
    verify(OUT/"congelado_sello.json")
    record=OUT/"victimas_registro_sello.json"
    seal(record,[ROOT/"VICTIMAS.md",ROOT/"victims_r4.py",OUT/"congelado_sello.json",OUT/"resultados.json"])
    close=OUT/"victimas_cierre.json"
    if close.exists():
        verify(close)
        return
    jobs=[(p,i) for i in range(0,N,GROUP) for p in PANELS]
    parallel(run_group,jobs,workers)
    result={p:summarize(p) for p in PANELS}
    save_json(OUT/"victimas_resultado.json",result)
    seal(close,[record,OUT/"victimas_resultado.json",*(receipt(blockfile(p,i,b)) for p,i in jobs for b in range(5))])
    print("Contraste de víctimas completado",flush=True)

if __name__=="__main__":
    campaign()
