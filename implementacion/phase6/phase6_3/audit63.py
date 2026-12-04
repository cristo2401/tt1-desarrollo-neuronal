"""Independent dose ledger, native checkpoint replay and blind scoring of all delivered students."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from itertools import permutations
import numpy as np
from base63 import OUT,ROOT,PANELS,PILOT,unit,rng
from anatomy53 import CODES,padded_memory,select
from calendar63 import ARMS
from campaign_r8 import seal
from common53 import check
from ecology63 import Environment,stream_spec,transfer_visit,structure
from lesions import read_student
from life53 import Visit,balanced,rules
from neurodev_galaxy2.durability import load_json,save_json
from risk53 import policy
from sensors53 import ARITY,NATIVE,DOMAINS,dataset
from sensors63 import bank,splits,path as sensor_path

def snapshots(path):
    with np.load(path,allow_pickle=False) as f:
        return json.loads(f["checkpoints"].tobytes())

def confidence(m,tag,x,truth,k):
    bit=np.column_stack([head.predict(tag,x) for head in m.body.heads])
    values=(bit@CODES[ARITY[k]].T)/.65
    exp=np.exp(values-values.max(1,keepdims=True))
    return exp[np.arange(len(truth)),truth]/exp.sum(1)

def score(m,env,k,exam):
    x,y=exam
    tag=m.router.resolve(k,env.data["alumno",k].signature,False)
    return balanced(m.body.prediction(tag,x,ARITY[k]),y,ARITY[k])

def expected_steps(arm,phase,qualified):
    if not qualified or arm in ("autonomo","aleatorio"): return (0,)*6
    if arm=="constante": return (2,)*6
    if arm=="gradual": return (2,2,1,0,1,0)
    if arm=="tardio": return (0,1,0,1,2,2)
    if arm=="repartido": return (1,)*6
    return (2,0,2,0,2,0) if phase==0 else (0,2,0,2,0,2)

def replay_lesson(env,c,spec,arm,start,teacher,family,selected,query,curves,events,end,counts):
    k=c["k"];d=env.data["alumno",k];m=read_student(start);bits=CODES[ARITY[k]]
    groups_per_step=expected_steps(arm,spec["pulse"],teacher is not None)
    if teacher is not None:
        mentor=read_student(teacher)
        donor=env.data[family,k]
        mt=mentor.router.resolve(k,donor.signature,False)
    for window,ids_s in enumerate(spec["support"]):
        tick=c["age"]+window
        tag=m.router.resolve(k,d.signature,True)
        memory=padded_memory(m.rows,tick%2)
        step_plan=select(m.body.heads[tick%2],tick,tag,memory,d.lx[ids_s],bits[d.ly[ids_s],tick%2],m.method,policy())
        assert step_plan.pack()==events[window]["plan"]
        guard=m.body.commit(step_plan,tag,tick,memory)
        current=[]
        for t in (2*window,2*window+1):
            assert (query[t]>=0).sum()==12*groups_per_step[t]
            for rail,ix in enumerate(spec["groups"][t]):
                seen=query[t,rail]
                asked=groups_per_step[t]==2 or (groups_per_step[t]==1 and spec["rails"][t]==rail)
                if asked:
                    np.testing.assert_array_equal(seen,d.lids[ix]);counts["teacher_raw_queries"]+=len(ix)
                else:
                    assert (seen==-1).all()
                order=selected[t,rail]
                assert len(set(order))==8 and np.all((order>=0)&(order<12))
                y=d.ly[ix]
                np.testing.assert_array_equal(y[order],y[:8])
                if arm=="aleatorio":
                    np.testing.assert_array_equal(order,np.arange(8))
                else:
                    val=-confidence(m,tag,d.lx[ix],y,k)
                    if asked: val+=confidence(mentor,mt,donor.lx[ix],y,k)
                    for cls in np.unique(y[:8]):
                        best=order[y[order]==cls]
                        other=np.setdiff1d(np.flatnonzero(y==cls),best)
                        assert not len(other) or val[best].min()>=val[other].max()-1e-12
            ix=np.take_along_axis(spec["groups"][t],selected[t],axis=1).ravel()
            x,y=d.lx[ix],bits[d.ly[ix]]
            if m.rows:
                memory=[m.rows[int(u*len(m.rows))] for u in spec["draw"][t]]
                rx,ry,rt=map(np.array,zip(*memory,strict=True))
            else: rx,ry,rt=x[:8],y[:8],np.full(8,tag)
            m.body.update(tag,x,y,rx,ry,rt,guard)
            np.testing.assert_allclose(m.readout(tag),curves[t+1],atol=1e-13,rtol=0)
            counts["native_lesson_updates"]+=1;current.append(ix)
        current=np.array(current)
        visit=Visit(env.tasks[k],k,d.signature,d.lx[ids_s],bits[d.ly[ids_s]],d.lx[current],bits[d.ly[current]],
                    spec["draw"][2*window:2*window+2],spec["reservoir"][window],d.lids[ids_s].tolist())
        m.retain(visit,tag)
    assert m.snapshot()==end
    assert set(end)=={"method","body","router","total","replay"} and all(np.isin(v[1],[-1,1]).all() for v in end["replay"])
    counts["exact_detached_checkpoints"]+=1

def one(job):
    p,i=job;world=Environment(p,i);t=load_json(unit("teaching",p,i));a=load_json(unit("autonomy",p,i))
    manifests=load_json(unit("detached",p,i))
    vault=snapshots(unit("vault",p,i,".npz"));ends=snapshots(unit("detached",p,i,".npz"))
    grades=unit("scores",p,i,".npz")
    with np.load(grades,allow_pickle=False) as f:
        scores,novels,after,scratch_scores=(f[key] for key in ("world","novel","after","scratch"))
    with np.load(unit("autonomy",p,i,".npz"),allow_pickle=False) as f:
        finals=json.loads(f["checkpoints"].tobytes())
        maps,stored_s,stored_bank,stored_current=(f[key] for key in ("maps","d_support","d_bank","d_current"))
    with np.load(unit("teaching",p,i,".npz"),allow_pickle=False) as f:
        curves,orders,queries,pools,public_support=(f[key] for key in ("curve","order","query","pool","support"))
    required={str(unit("detached",p,i,ext).relative_to(OUT)) for ext in (".json",".npz")}
    required.update(str(sensor_path(p,i,k,"alumno",r).relative_to(OUT)) for k in range(4) for r in ("experience","lesson"))
    assert set(a["read_files"])==required
    assert all(set(c)=={"k","cap","status","age"} for c in manifests["cases"])
    counts=Counter()
    tables=[];exam_D=[];mappings=rules(p,630000+i)[0]
    for k,task in enumerate(world.tasks):
        x,_,y,judge_ids=bank(p,i,k,"alumno","judge")
        d=world.data["alumno",k]
        assert not np.intersect1d(judge_ids,np.r_[d.ids,d.lids]).size
        prior=mappings[task];arity=ARITY[k]
        targets=maps[k,:,:len(prior)]
        tables.append((x,prior[y]));exam_D.append([(x,r[y]) for r in targets])
        assert np.all((maps[k,:,len(prior):]==-1)) and np.count_nonzero(targets[0]!=prior)==2
        assert all(np.array_equal(np.bincount(prior),np.bincount(b)) for b in targets)
        known={structure(z) for z in mappings if len(z)==len(prior) and len(np.unique(z))==arity}
        assert len({structure(targets[0]),structure(targets[1])}-known)==2
        perms=np.array(list(permutations(range(arity))))
        agreement=(perms[:,targets]==prior).mean(-1).max(0)
        assert agreement[1]<=agreement[0]
        counts["novel_rules_checked"]+=2
        for j,row in enumerate(t["donors"][k]):
            donor=read_student(vault["donors"][k][j]);family=row["family"];data=world.data[family,k];ix=data.parts["qual"]
            tag=donor.router.resolve(k,data.signature,False)
            sc=balanced(donor.body.prediction(tag,data.x[ix],arity),data.y[ix],arity)
            assert abs(sc-row["qual"])<1e-12
    expected_starts={}
    for row in t["examined"]:
        k,cap,status=row["k"],row["cap"],row["status"]
        start,e=world.pupil(k,cap,"alumno",vault["parents"][str(cap)] if status=="lesionado" else None)
        assert (start is not None)==row["eligible"]
        if start is not None: expected_starts[k,cap,status]=start
        if status=="lesionado": counts["lesions_rescreened"]+=1
    for j,c in enumerate(t["cases"]):
        k,cap,status=c["k"],c["cap"],c["status"];d=world.data["alumno",k]
        assert expected_starts[k,cap,status]==vault["starts"][j]
        spec=stream_spec(world,k,cap,status);nearfar=maps[k,:,:len(NATIVE[k])]
        np.testing.assert_array_equal(pools[j],d.lids[spec["groups"]])
        np.testing.assert_array_equal(public_support[j],d.lids[spec["support"]])
        np.testing.assert_array_equal(stored_s[j],d.lids[spec["d_support"]])
        np.testing.assert_array_equal(stored_bank[j],d.lids[spec["d_bank"]])
        np.testing.assert_array_equal(stored_current[j],d.lids[spec["d_current"]])
        ids=np.r_[pools[j].ravel(),public_support[j].ravel(),stored_s[j],stored_bank[j]]
        assert len(ids)==len(np.unique(ids))==272 and len(np.unique(stored_current[j].ravel()[:64]))==64
        counts["cases"]+=1
        who=c["assignment"]["random"]
        teacher=vault["donors"][k][who] if who is not None else None
        family=t["donors"][k][who]["family"] if who is not None else None
        for ai,arm in enumerate(ARMS):
            start=vault["starts"][j];exam=a["cases"][j]["arms"][ai]
            replay_lesson(world,c,spec,arm,start,teacher,family,orders[j,ai],queries[j,ai],curves[j,ai],
                          c["events"][ai],ends[j][ai],counts)
            initial=read_student(ends[j][ai]);delayed=read_student(finals[j][ai]["delayed"])
            assert delayed.total-initial.total==4*192
            for ti,m in ((0,initial),(-1,delayed)):
                for dom,tab in enumerate(tables):
                    assert abs(score(m,world,dom,tab)-scores[j,ai,ti,dom])<1e-10
                    counts["native_exam_scores"]+=1
            retained=initial.body.heads[0].routes[c["evidence"]["tag"]]==delayed.body.heads[0].routes.get(c["evidence"]["tag"])
            assert retained==exam["same"]
            for q,tab in enumerate(exam_D[k]):
                last=read_student(finals[j][ai]["after"][q])
                assert abs(score(delayed,world,k,tab)-novels[j,ai,q,0])<1e-10
                assert abs(score(last,world,k,tab)-novels[j,ai,q,-1])<1e-10
                assert last.total==delayed.total+192
                for dom,old in enumerate(tables):assert abs(score(last,world,dom,old)-after[j,ai,q,dom])<1e-10
                counts["native_exam_scores"]+=6
            if k==i%4 and arm in ("gradual","constante","repartido","autonomo"):
                model=read_student(ends[j][ai])
                for tick,domain in enumerate(spec["others"]):
                    assert domain!=k
                    v=world.visit("alumno",domain,"interference",k,tick)
                    ev=model.encounter(v,c["age"]+3+tick,"inferred",policy(),False)
                    assert ev["plan"]==exam["events"][tick]["plan"]
                    counts["interference_encounters_replayed"]+=1
                assert model.snapshot()==finals[j][ai]["delayed"]
                for q,mapping in enumerate(nearfar):
                    model=read_student(finals[j][ai]["delayed"])
                    v=transfer_visit(world,k,spec,mapping)
                    native=model.encounter(v,c["age"]+7,"inferred",policy(),True)
                    assert model.snapshot()==finals[j][ai]["after"][q]
                    x,y=exam_D[k][q]
                    w=np.array(native["steps"]["2"])
                    pred=(x[:,1,None]+x@w.T)@CODES[ARITY[k]].T
                    assert abs(balanced(pred.argmax(1),y,ARITY[k])-novels[j,ai,q,3])<1e-10
                    counts["novel_encounters_replayed"]+=1
        if k==i%4:
            from life53 import Learner
            for q,mapping in enumerate(nearfar):
                novice=Learner("paired",cap)
                assert abs(score(novice,world,k,exam_D[k][q])-scratch_scores[j,q,0])<1e-10
                novice.encounter(transfer_visit(world,k,spec,mapping),0,"inferred",policy(),False)
                assert abs(score(novice,world,k,exam_D[k][q])-scratch_scores[j,q,-1])<1e-10
                counts["scratch_controls_replayed"]+=1
    counts["autonomous_input_files"]=len(required)
    return dict(counts)

def check_paired(panel,n,reference):
    values=[]
    for i in range(n):
        meta=load_json(unit("teaching",panel,i))
        with np.load(unit("scores",panel,i,".npz"),allow_pickle=False) as f: w=f["world"]
        student={"nuevo":[],"lesionado":[]}
        for j,c in enumerate(meta["cases"]):
            k=c["k"];d=w[j,1,-1,k]-w[j,0,-1,k]
            student[c["status"]].append(d)
        if all(student.values()):values.append(sum(np.mean(v) for v in student.values())/2)
    x=np.asarray(values)
    draws=rng("paired bootstrap",len(x)).integers(len(x),size=(10000,len(x)))
    np.testing.assert_allclose([x.mean(),*np.quantile(x[draws].mean(1),[.025,.975])],
                               [reference["mean"],*reference["ci"]],rtol=0,atol=1e-14)

def audit(workers=12):
    end=OUT/"audit_seal.json"
    if end.exists():check(end);return
    check(OUT/"results_seal.json")
    n=load_json(OUT/"allocation.json")["n"];jobs=[(PILOT,i) for i in range(8)]+[(p,i) for i in range(n) for p in PANELS]
    for k in range(4):
        _,y,orig=dataset(k);g=splits(k,y,orig)
        unique=np.concatenate(list(g.values()));assert len(unique)==len(np.unique(unique))
        for p,i in jobs:
            for f in ("alumno","externo"):
                for role in (("lesson","experience","judge") if f=="alumno" else ("lesson","experience")):
                    _,_,native,ids=bank(p,i,k,f,role)
                    assert np.array_equal(ids,g[role+"_"+p]) and np.array_equal(native,y[ids])
    counts={p:Counter() for p in (PILOT,*PANELS)}
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context("fork")) as pool:
        for (p,_),result in zip(jobs,pool.map(one,jobs),strict=True):counts[p].update(result)
    rs=load_json(OUT/"results.json")["panels"]
    for p in PANELS:
        assert counts[p]["teacher_raw_queries"]==sum(v["total"] for v in rs[p]["consultas"].values())
        check_paired(p,n,rs[p]["contrastes"]["gradual-constante"]["A"][-1])
    fn=OUT/"audit.json"
    save_json(fn,dict(counts={p:dict(v) for p,v in counts.items()},independent_primary=True,
                       reader_models=8*len(jobs),private_exams_disjoint=True))
    seal(end,[fn,OUT/"results_seal.json",ROOT/"audit63.py"])
    print("Auditoría nativa completa.",flush=True)
