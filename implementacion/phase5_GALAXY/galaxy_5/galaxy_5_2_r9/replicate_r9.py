from dataclasses import asdict
from itertools import combinations
import numpy as np
import torch

import campaign_r8 as old
from arena_r9 import (ART,ROOT,CAPS,EVAL_IDS,RULES,Encounter,BLOCK,REPLAY,STEPS,banks_for,encode,make,rng)
from controller import frame,decision
from neurodev_galaxy2.durability import load_json,save_json,worker_lock
from organism import Action,Organism,fit_visit
from rollout_r9 import grade_record
from run_r9 import components
from stats_r8 import ci
from streams import ancestry,stream_hash

OUT=ROOT/"analysis"/"replication"
TYPES=("balanced","two_six")
ARMS=("r8_menu","direct","proto","guarded")
ORDER=((0,1,3,0,2,4,5,1,3,2,5,4),(1,3,0,4,1,2,5,0,2,3,4,5))


def design(rid,o,regime):
    gen=rng("replicate",rid,o)
    tags=gen.permutation(6).tolist()
    patterns=RULES["EVAL"]
    if regime=="two_six":
        patterns=np.zeros((28,8),np.int8)
        for j,ix in enumerate(combinations(range(8),2)):
            patterns[j,list(ix)]=1
    rules=patterns[gen.choice(len(patterns),4,replace=False)].copy()
    rules^=gen.integers(2,size=(4,1),dtype=np.int8)
    a,b=("G","S") if gen.integers(2) else ("S","G")
    domains=(a,b,b,"M",a,"M")
    identities=(0,1,0,2,1,3)
    return [tags[j] for j in ORDER[o]],{tags[j]:(domains[j],rules[identities[j]]) for j in range(6)},dict(zip(tags,identities))


def stream_for(rid,o,regime,banks):
    sequence,specs,_=design(rid,o,regime)
    hist,counts={},{}
    result=[]
    for t,task in enumerate(sequence):
        def sample(role,n,mode):
            return make(banks["rep_"+role],specs[task],n,rng("rep data",rid,o,t,role),mode)
        support=sample("support",16,"iid")
        x,y=sample("current",STEPS*BLOCK,"balanced")
        items=[(k,f,v) for k,b in sorted(hist.items()) for f,v in b]
        if items:
            tags=np.array([i[0] for i in items])
            mx=np.stack([i[1] for i in items])
            my=np.array([i[2] for i in items])
            draw=rng("rep stream",rid,o,t).integers(len(my),size=STEPS*REPLAY)
            rx,ry,rt=mx[draw],my[draw],tags[draw]
        else:
            mx,my,tags=np.empty((0,8)),np.empty(0),np.empty(0,dtype=int)
            rx,ry=sample("extra",STEPS*REPLAY,"balanced")
            rt=np.full(len(ry),task)
        result.append(Encounter(task,support,x.reshape(STEPS,BLOCK,8),y.reshape(STEPS,BLOCK),
                    rx.reshape(STEPS,REPLAY,8),ry.reshape(STEPS,REPLAY),rt.reshape(STEPS,REPLAY),(mx,my,tags)))
        bucket=hist.setdefault(task,[])
        n=counts.get(task,0)
        gen=rng("rep reservoir",rid,o,t)
        for f,v in zip(x,y,strict=True):
            n+=1
            ix=n-1 if n<=8 else int(gen.integers(n))
            if ix<8:
                if n<=8:
                    bucket.append((f.copy(),v))
                else:
                    bucket[ix]=(f.copy(),v)
        counts[task]=n
    return result


def guarded(f,i,j):
    if i==j:
        return i
    passes=(f.trained[j] and f.historic[j,1]>=15/16 and f.historic[j,1]>f.historic[i,1]
            and f.historic[j,5]>=f.historic[j,4]-.01)
    return j if passes else i


def run_arms(rid,o,regime,k,stream,settings,parts):
    prior,models,enc=parts
    result={}
    for method in ARMS:
        m=Organism(k,"dynamic")
        stages=[]
        for t,e in enumerate(stream):
            f=frame(m,e,t,prior)
            i=decision(f,"direct",settings["direct"]["h"],models,enc)
            j=decision(f,"proto",settings["proto"]["h"],models,enc)
            if method=="guarded":
                pick=guarded(f,i,j)
            elif method=="proto":
                pick=j
            elif method=="direct":
                pick=i
            else:
                pick=decision(f,method,0.,models,enc)
            a=f.actions[pick]
            m.apply(a,e.task,t)
            fit_visit(m,e,steps=1)
            one=m.snapshot()
            fit_visit(m,e,first=1)
            m.check()
            stages.append(dict(task=e.task,action=asdict(a),one=one,post=m.snapshot(),prechecks=f.concrete,
                   source_kind="existing" if f.trained[pick] else "neutral",shadow={},
                   disagree=i!=j,override=method=="guarded" and pick!=i))
        result[method]=dict(stages=stages,cap=k,kind="dynamic")
    return result


def replica_worker(rid):
    choice=load_json(ART/"choice.json")
    assert choice["metric"]=="proto" and choice["simple"]=="direct"
    parts=components()
    banks=banks_for(rid,("rep_current","rep_extra","rep_support"))
    for reg in TYPES:
        for o in range(2):
            stream=stream_for(rid,o,reg,banks)
            digest=stream_hash(stream)
            for k in CAPS:
                path=OUT/"decisions"/f"{rid}_{reg}_{o}_{k}.json"
                if path.exists():
                    assert load_json(path)["stream"]==digest
                    continue
                records=run_arms(rid,o,reg,k,stream,choice["settings"]["dynamic"],parts)
                assert stream_hash(stream)==digest
                save_json(path,dict(arms=records,stream=digest),exclusive=True)
    return rid


def balanced_accuracy(model,task,data):
    x,y=data
    pred=model.predict(task,x)>0
    return .5*(pred[y>0].mean()+(~pred[y<0]).mean())


def score_worker(rid):
    bank=banks_for(rid,("rep_test",))["rep_test"]
    path=OUT/"scores"/f"{rid}.json"
    if path.exists():
        load_json(path)
        return rid
    results=[]
    for reg in TYPES:
        for o in range(2):
            _,specs,origins=design(rid,o,reg)
            ext={task:make(bank,spec,512,rng("rep test",rid,o,task),"balanced") for task,spec in specs.items()}
            for k in CAPS:
                data=load_json(OUT/"decisions"/f"{rid}_{reg}_{o}_{k}.json")
                for method,rec in data["arms"].items():
                    report=grade_record(rec,ext,origins)
                    transfer=[]
                    m=Organism(k,"dynamic")
                    for t,(rr,s) in enumerate(zip(report["rows"],rec["stages"],strict=True)):
                        task=s["task"]
                        m.apply(Action(**s["action"]),task,t)
                        if rr["alias"]:
                            transfer.append(balanced_accuracy(m,task,ext[task]))
                        m=Organism.restore(s["post"])
                    previous=set(ext)-{rec["stages"][-1]["task"]}
                    results.append(dict(regime=reg,order=o,cap=k,arm=method,**report["metrics"],
                        balanced_transfer=float(np.mean(transfer)),balanced_retention=float(np.mean([balanced_accuracy(m,j,ext[j]) for j in previous])),
                        disagreements=sum(s["disagree"] for s in rec["stages"]),overrides=sum(s["override"] for s in rec["stages"])))
    save_json(path,dict(rows=results))
    return rid


def totals():
    data={rid:load_json(OUT/"scores"/f"{rid}.json")["rows"] for rid in EVAL_IDS}
    result={}
    for reg in TYPES:
        keys=("transfer","retention","acquire","balanced_transfer","balanced_retention")
        vec={}
        sums={}
        for arm in ARMS:
            by=[[r for r in data[rid] if r["arm"]==arm and r["regime"]==reg] for rid in EVAL_IDS]
            vec[arm]={k:np.array([np.mean([r[k] for r in rows]) for rows in by]) for k in keys}
            sums[arm]={k:sum(r[k] for rows in by for r in rows) for k in ("disagreements","overrides")}
        pairs=(("guarded","direct"),("direct","r8_menu"),("proto","direct"),("proto","r8_menu"))
        result[reg]=dict(table={a:{k:ci(v) for k,v in d.items()} for a,d in vec.items()},behavior=sums,
          contrasts={a+"-"+b:{k:ci(vec[a][k]-vec[b][k]) for k in keys} for a,b in pairs})
    checks={}
    for pair,delta in (("guarded-direct",.01),("direct-r8_menu",.03)):
        d=result["balanced"]["contrasts"][pair]
        checks[pair]=dict(transfer=d["transfer"]["mean"]>=delta and d["transfer"]["ci"][0]>0,
                         retention=d["retention"]["ci"][0]>=-.02,acquisition=d["acquire"]["ci"][0]>=-.02)
    save_json(OUT/"summary.json",dict(results=result,criteria=checks))


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    device="cuda" if torch.cuda.is_available() else "cpu"
    with worker_lock(OUT/".lock"):
        old.verify(load_json(ART/"complete.json")["files"])
        old.seal(OUT/"protocol.json",[ROOT/"REPLICATION.md",ROOT/"replicate_r9.py",ART/"complete.json"])
        if (OUT/"complete.json").exists():
            old.verify(load_json(OUT/"complete.json")["files"])
            return
        lib,sel=ancestry()
        frozen=OUT/"decisions_seal.json"
        if not frozen.exists():
            roles=("rep_support","rep_current","rep_extra")
            for g in range(6):
                encode(g,"fresh",lib,sel,roles,device)
            old.parallel(replica_worker,EVAL_IDS)
            old.seal(frozen,[OUT/"protocol.json",*old.tree(OUT/"decisions"),*(p for r in roles for p in old.tree(ART/"sensors"/r))])
        old.verify(load_json(frozen)["files"])
        for g in range(6):
            encode(g,"fresh",lib,sel,("rep_test",),device)
        old.parallel(score_worker,EVAL_IDS)
        totals()
        old.seal(OUT/"complete.json",old.tree(OUT)+old.tree(ART/"sensors"/"rep_test"))
        print("Réplica concluida.")


if __name__=="__main__":
    main()
