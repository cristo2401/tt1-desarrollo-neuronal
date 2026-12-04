"""Independent checkpoint replay, trial accounting and cross-panel split checks."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import numpy as np
from base62 import OUT, PANELS, PILOT, ROOT, rng, unit
from campaign_r8 import seal
from common53 import check
from ecology62 import World, probabilities
from experiment import sha
from grade62 import balanced_scores
from lesions import read_student
from life53 import Learner, balanced, rules
from anatomy53 import CODES
from neurodev_galaxy2.durability import load_json, save_json
from risk53 import policy
from sensors53 import ARITY, DOMAINS, dataset
from sensors62 import FAMILIES, addr, bank, partition
from teach62 import ARMS

def curve_replay(state,mentor_state,family,world,k,order,pool,life_case,temperature,entropy_goal,arm):
    d=world.data["alumno",k]
    m=read_student(state)
    tag=m.router.resolve(k,d.signature,False)
    rnd=rng("lesson",world.panel,world.life,k,life_case["capacity"],life_case["status"])
    positions=rnd.permutation(len(d.ly))[:288].reshape(12,24)
    assert np.array_equal(pool,d.lids[positions])
    draws=rnd.random((12,8)); keep=rnd.random(192)
    cm=np.stack([head.common for head in m.body.heads])
    lc=np.stack([head.weights(head.routes[tag]) for head in m.body.heads])
    bitcode=CODES[ARITY[k]]
    curves=[cm+lc]
    packed=np.take_along_axis(positions,order,axis=1)
    if mentor_state is not None:
        other=Learner.restore(mentor_state)
        teacher=world.weight(other,family,k)
    for t,ids in enumerate(packed):
        x=d.lx[ids];y=d.ly[ids]; target=bitcode[y]
        if arm in ("uniforme_prob","adaptativo_prob","vivo_prob","permutado","hermano","externo") and mentor_state is not None:
            donor_x=world.data[family,k].lx[ids]
            values=donor_x@teacher.T+donor_x[:,1,None]
            q=probabilities(values@bitcode.T,temperature)
            if arm=="permutado": q=q[:,np.roll(np.arange(ARITY[k]),1)]
            target=.65*target+.35*q@bitcode
        elif arm=="suavizado" and mentor_state is not None:
            # Solve entropy with an independent root finder, using only the pilot constant.
            from scipy.optimize import brentq
            n=ARITY[k]
            def f(p):
                return -(p*np.log(p)+(1-p)*np.log((1-p)/(n-1)))-entropy_goal
            p=brentq(f,1/n,1-1e-15)
            q=np.full((len(y),n),(1-p)/(n-1))
            q[np.arange(len(y)),y]=p
            target=.65*target+.35*q@bitcode
        fresh=(x@(cm+lc).T+x[:,1,None]-target).T@x
        if m.rows:
            memory=[m.rows[int(v*len(m.rows))] for v in draws[t]]
            rx,ry,rt=map(np.asarray,zip(*memory,strict=True))
        else:
            rx,ry,rt=x[:8],bitcode[y[:8]],np.full(8,tag)
        shared_gradient=[];local_gradient=[]
        for b,h in enumerate(m.body.heads):
            residual=rx[:,1]+rx@cm[b]-ry[:,b]
            same=[]
            for j,rtag in enumerate(rt):
                link=h.routes.get(int(rtag))
                same.append(link==h.routes[tag])
                if same[-1]: residual[j]+=rx[j]@lc[b]
                elif link is not None: residual[j]+=rx[j]@h.weights(link)
            shared_gradient.append(residual@rx)
            local_gradient.append((residual*same)@rx)
        cm=cm-.09*(fresh+np.stack(shared_gradient))/24
        lc=lc-.36*(fresh+np.stack(local_gradient))/24
        curves.append(cm+lc)
    # Expected hard replay is constructed without consulting the original learner's retain function.
    rows=list(state["replay"]);total=state["total"]
    for pos,u in zip(packed.ravel(),keep,strict=True):
        total+=1
        slot=total-1 if total<=48 else int(u*total)
        item=[d.lx[pos].tolist(),bitcode[d.ly[pos]].tolist(),tag]
        if slot<len(rows): rows[slot]=item
        elif slot<48: rows.append(item)
    return np.stack(curves),rows,total

def native_acc(m,world,k,table):
    x,y=table
    tag=m.router.resolve(k,world.data["alumno",k].signature,False)
    return balanced(m.body.prediction(tag,x,ARITY[k]),y,ARITY[k])

def one(job):
    panel,life=job
    cfg=load_json(OUT/"choice.json")
    temp=1 if panel==PILOT else cfg["temperature"]
    e=[.55*np.log(a) for a in ARITY] if panel==PILOT else cfg["entropy"]
    w=World(panel,life); rec=load_json(unit("traces",panel,life))
    with np.load(unit("traces",panel,life,".npz"),allow_pickle=False) as arrays:
        checkpoints=json.loads(arrays["checkpoints"].tobytes())
        pool,order,curves,worlds=(arrays[s] for s in ("pool","order","curve","world"))
    with np.load(unit("scores",panel,life,".npz"),allow_pickle=False) as scores:
        exam=scores["world"]
    teachers=checkpoints["teachers"]
    tables=[]
    maps,_=rules(panel,620000+life)
    counts=Counter()
    counts["cases"]=len(rec["cases"])
    teacher_predictions={}
    for k,domain in enumerate(DOMAINS):
        x,_,native,_=bank(panel,life,"alumno",k,"judge")
        tables.append((x,maps[rec["tasks"][k]][native]))
        for j in range(4):
            family=FAMILIES[j//2];data=w.data[family,k]
            m=read_student(teachers[k*4+j]);tag=m.router.resolve(k,data.signature,False)
            iq,im=data.parts["qual"],data.parts["match"]
            qual=balanced(m.body.prediction(tag,data.x[iq],ARITY[k]),data.y[iq],ARITY[k])
            np.testing.assert_allclose(qual,rec["teachers"][k][j]["qual"],atol=1e-14)
            teacher_predictions[k,j]=m.body.prediction(tag,data.x[im],ARITY[k])
            counts["mentor_body_training"]+=m.total
            counts["mentor_body_support"]+=4*8
            counts["mentor_cache_queries"]+=len(data.ly)
            counts["mentor_qualification_queries"]+=len(iq)
            counts["mentor_matching_queries"]+=len(im)
    for i,(c,states) in enumerate(zip(rec["cases"],checkpoints["students"],strict=True)):
        k=c["k"];d=w.data["alumno",k]
        asn=c["assignment"];rand=asn["random"]; pair=asn["pair"]
        pupil=read_student(states["initial"]); tag=c["evidence"]["tag"]
        h=pupil.body.heads[0]
        counts[f"active_{16*(1+len(h.live))}"]+=1
        assert not any(np.any(head.weights(head.routes[tag])) for head in pupil.body.heads)
        assert (pupil.total==0)==(c["status"]=="nuevo")
        if c["status"]=="lesionado":
            assert c["evidence"]["drop"]>=.1-1e-12 and c["evidence"]["anchor"]>=1/ARITY[k]+.1-1e-12
        im=d.parts["match"];wrong=pupil.body.prediction(tag,d.x[im],ARITY[k])!=d.y[im]
        for j in range(4):
            expected=(teacher_predictions[k,j][wrong]==d.y[im][wrong]).mean() if wrong.any() else None
            if expected is None: assert asn["complement"][j] is None
            else: assert abs(expected-asn["complement"][j])<1e-12
        for ids in pool[i]:
            assert len(np.unique(ids))==24
        assert len(np.unique(pool[i]))==288
        assert not np.intersect1d(pool[i],d.ids).size
        for a,b in ((0,1),(2,3),(2,5),(2,6)):
            assert np.array_equal(order[i,a],order[i,b])
        if pair:
            assert pair[0]<2<=pair[1] and rand in pair and asn["rule"] in pair
            assert abs(rec["teachers"][k][pair[0]]["qual"]-rec["teachers"][k][pair[1]]["qual"])<=.05+1e-12
            member=8+pair.index(rand)
            assert np.array_equal(curves[i,3],curves[i,member]) and np.array_equal(worlds[i,3],worlds[i,member])
        if rand is None:
            assert not asn["qualified"] and np.all(curves[i]==curves[i,0]) and np.all(worlds[i]==worlds[i,0])
        id_to_y=dict(zip(d.lids,d.ly,strict=True))
        y=np.array([[id_to_y[raw] for raw in batch] for batch in pool[i]])
        for j,arm in enumerate(ARMS):
            z=order[i,j]
            assert ((z>=0)&(z<24)).all()
            assert all(len(set(row))==16 for row in z)
            np.testing.assert_array_equal(np.sort(np.take_along_axis(y,z,axis=1)),np.sort(y[:,:16],axis=1))
            selected=np.take_along_axis(pool[i],z,axis=1)
            assert len(np.unique(selected))==192
            teacher=pair[j-8] if j>=8 and pair else rand
            snap=teachers[k*4+teacher] if teacher is not None else None
            family=FAMILIES[teacher//2] if teacher is not None else None
            pred,hard,total=curve_replay(states["initial"],snap,family,w,k,z,pool[i],c,temp,e[k],arm)
            np.testing.assert_allclose(curves[i,j],pred,atol=3e-11,rtol=1e-11)
            assert hard==states["immediate"][j]["replay"] and total==states["immediate"][j]["total"]
            counts["independent_updates"]+=12
            for moment,t in (("immediate",1),("final",5)):
                m=read_student(states[moment][j])
                np.testing.assert_allclose(w.world_weights(m),worlds[i,j,t],atol=1e-13)
                for dom,table in enumerate(tables):
                    assert abs(native_acc(m,w,dom,table)-exam[i,j,t,dom])<1e-10
                    counts["independent_exam_scores"]+=1
            if j in (0,3) and k==life%4:
                repeat=read_student(states["immediate"][j])
                for s,dom in enumerate(c["interference"]):
                    assert k!=dom
                    v=w.visit("alumno",dom,"interference",k,s)
                    repeat.encounter(v,10+s,"inferred",policy(),False)
                    counts["native_interference_visits"]+=1
                assert repeat.snapshot()==states["final"][j]
            counts["arm_trajectories"]+=1
        if rand is not None:
            counts["adaptive_changed_batches"]+=int(np.any(order[i,2]!=order[i,0],axis=1).sum())
            counts["adaptive_batches"]+=12
            counts["yoke_changed_batches"]+=int(np.any(order[i,2]!=order[i,7],axis=1).sum())
            counts["live_changed_batches"]+=int(np.any(order[i,3]!=order[i,4],axis=1).sum())
    return dict(counts)

def audit():
    check(OUT/"results_seal.json")
    end=OUT/"audit_seal.json"
    if end.exists():
        check(end);return
    cfg=load_json(OUT/"choice.json")
    jobs=[(PILOT,i) for i in range(8)]+[(p,i) for p in PANELS for i in range(cfg["n"])]
    raw={}
    for k,d in enumerate(DOMAINS):
        _,labels,orig=dataset(k)
        roles=partition(k,labels,orig)
        assert sum(map(len,roles.values()))==len(set(np.concatenate(list(roles.values())).tolist()))
        raw[d]={role:len(v) for role,v in roles.items()}
        for p,i in jobs:
            for family in FAMILIES:
                for role in ("experience","lesson",*(("judge",) if family=="alumno" else ())):
                    _,_,native,ids=bank(p,i,family,k,role)
                    assert np.array_equal(ids,roles[role+"_"+p]) and np.array_equal(native,labels[ids])
    counters={p:Counter() for p in (PILOT,*PANELS)}
    with ProcessPoolExecutor(max_workers=12,mp_context=mp.get_context("fork")) as pool:
        for (p,_),result in zip(jobs,pool.map(one,jobs),strict=True): counters[p].update(result)
    receipt=OUT/"pilot_serialization_receipt/numerical_files.json"
    if receipt.is_file():
        for name,h in json.loads(receipt.read_text()).items(): assert sha(OUT/name)==h
    output=OUT/"audit.json"
    save_json(output,{"panels":{p:dict(v) for p,v in counters.items()},"raw":raw,"unique_family_readers":len(jobs)*8,
                "matched_ids":"same raw ID for each pair of readers","pilot_numerical_receipt_verified":receipt.is_file()})
    sources=[OUT/"results_seal.json",ROOT/"audit62.py",output]
    if receipt.is_file(): sources+=list(receipt.parent.glob("*"))
    seal(end,sources)
    print("Auditoría independiente finalizada",sum(v["independent_updates"] for v in counters.values()),flush=True)
