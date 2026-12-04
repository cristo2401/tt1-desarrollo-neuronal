"""Post-confirmation factorial ablation of continued learners on the two novel rules."""
import json
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from time import perf_counter
import numpy as np
from base63 import ROOT,OUT,PANELS,unit,npz
from audit63 import score as native_score
from campaign_r8 import seal
from common53 import check
from ecology63 import Environment,stream_spec,transfer_visit
from experiment import sha
from grade61 import balanced_scores
from lesions import read_student
from life53 import Learner
from neurodev_galaxy2.durability import load_json,save_json,worker_lock
from risk53 import policy
from sensors53 import ARITY,NATIVE
from sensors63 import bank
from stats63 import ID,estimate

R=OUT/"diagnostico_D"
ARMS=("intacto","solo_pesos","solo_replay","solo_estructura","nuevo_mismo_reloj")

def intervene(snapshot,arm,cap):
    if arm=="nuevo_mismo_reloj":return Learner("paired",cap)
    m=read_student(snapshot)
    if arm in ("solo_replay","solo_estructura"):m.body.zero()
    if arm in ("solo_pesos","solo_estructura"):
        m.rows=[];m.total=0
    return m

def item(panel,life,kind):
    return R/kind/f"{panel}_{life:03}.npz"

def develop(job):
    p,i=job
    dest=item(p,i,"traces")
    if dest.exists():
        with np.load(dest,allow_pickle=False) as f: assert {"D","previous","final"}==set(f.files)
        return
    world=Environment(p,i,student_only=True)
    meta=load_json(unit("autonomy",p,i))
    with np.load(unit("autonomy",p,i,".npz"),allow_pickle=False) as f:
        maps=f["maps"]; native_novel=f["novel"];native_after=f["after"]
        stored=json.loads(f["checkpoints"].tobytes())
    curves=[];inits=[];finals=[]
    for j,c in enumerate(meta["cases"]):
        k=c["k"];idx=ID["gradual"];s=stream_spec(world,k,c["cap"],c["status"])
        original=stored[j][idx]["delayed"]
        prev=[];ds=[];after=[]
        for a,arm in enumerate(ARMS):
            base=intervene(original,arm,c["cap"])
            prev.append(world.world_weights(base))
            state=base.snapshot()
            dw=[];fw=[]
            for q,mp_ in enumerate(maps[k,:,:len(NATIVE[k])]):
                learner=read_student(state)
                pre=world.weight(learner,"alumno",k)
                event=learner.encounter(transfer_visit(world,k,s,mp_),c["age"]+7,"inferred",policy(),True)
                dw.append(np.stack([pre,np.asarray(event["steps"]["2"]),np.asarray(event["steps"]["12"])]))
                fw.append(world.world_weights(learner))
                if a==0:
                    assert learner.snapshot()==stored[j][idx]["after"][q]
                    np.testing.assert_allclose(dw[-1],native_novel[j,idx,q,[0,3,5]],atol=1e-13)
                    np.testing.assert_allclose(fw[-1],native_after[j,idx,q],atol=1e-13)
            ds.append(dw);after.append(fw)
        assert original==stored[j][idx]["delayed"]
        curves.append(ds);inits.append(prev);finals.append(after)
    npz(dest,D=np.asarray(curves),previous=np.asarray(inits),final=np.asarray(finals))

def examine(job):
    p,i=job;dest=item(p,i,"scores")
    if dest.exists():
        with np.load(dest,allow_pickle=False) as f: assert {"D","previous","final"}==set(f.files)
        return
    world=Environment(p,i,student_only=True)
    meta=load_json(unit("autonomy",p,i))
    with np.load(unit("autonomy",p,i,".npz"),allow_pickle=False) as f: maps=f["maps"]
    with np.load(item(p,i,"traces"),allow_pickle=False) as f:w,prev,fin=f["D"],f["previous"],f["final"]
    tables=[];dt=[]
    for k,task in enumerate(world.tasks):
        x,_,y,_=bank(p,i,k,"alumno","judge")
        tables.append((x,world.maps[task][y],ARITY[k]))
        dt.append([(x,mp_[:len(NATIVE[k])][y],ARITY[k]) for mp_ in maps[k]])
    score_d=np.stack([np.stack([balanced_scores(w[j,:,q],*tab) for q,tab in enumerate(dt[c["k"]])],axis=1)
                      for j,c in enumerate(meta["cases"])])
    start=np.stack([balanced_scores(prev[:,:,d],*e) for d,e in enumerate(tables)],axis=-1)
    last=np.stack([balanced_scores(fin[...,d,:,:],*e) for d,e in enumerate(tables)],axis=-1)
    with np.load(unit("scores",p,i,".npz"),allow_pickle=False) as f:
        reference=f["novel"][:,ID["gradual"]]
        np.testing.assert_allclose(score_d[:,0],reference[:,:,:][:,:,[0,3,5]],atol=1e-12)
        np.testing.assert_allclose(last[:,0],f["after"][:,ID["gradual"]],atol=1e-12)
    npz(dest,D=score_d,previous=start,final=last)

def effects(values):
    full,weights,replay,empty,new=values
    return dict(pesos=((full-replay)+(weights-empty))/2,replay=((full-weights)+(replay-empty))/2,
                interaccion=full-weights-replay+empty,vaciar_replay_con_pesos=weights-full,
                borrar_pesos_con_replay=replay-full,estructura_vs_nuevo=empty-new)

def analyze(n):
    results={}
    for panel in PANELS:
        rows=[]
        for i in range(n):
            meta=load_json(unit("autonomy",panel,i))
            with np.load(item(panel,i,"scores"),allow_pickle=False) as f: d,prev,fin=f["D"],f["previous"],f["final"]
            with np.load(unit("scores",panel,i,".npz"),allow_pickle=False) as f: fresh=f["scratch"]
            for j,c in enumerate(meta["cases"]):
                k=c["k"];rows.append(dict(life=i,status=c["status"],D=d[j],A=fin[j,:,:,k],old=np.delete(fin[j],k,axis=-1).mean(-1),
                            initial=prev[j,:,k],fresh=fresh[j][:,[0,3,5]]))
        summary={}
        for q,name in enumerate(("cercana","distante")):
            part={}
            for label in effects(np.arange(5)).keys():
                part[label]=dict(D=[estimate(rows,lambda c,t=t:effects(c["D"][:,q,t])[label]) for t in range(3)],
                                 A=estimate(rows,lambda c:effects(c["A"][:,q])[label]),
                                 otras=estimate(rows,lambda c:effects(c["old"][:,q])[label]),
                                 A_previa=estimate(rows,lambda c:effects(c["initial"])[label]))
            part["nuevo_reloj_vs_nacimiento"]=[estimate(rows,lambda c,t=t:c["D"][4,q,t]-c["fresh"][q,t]) for t in range(3)]
            part["absoluto"]={s:[estimate(rows,lambda c,t=t,a=a:c["D"][a,q,t]) for t in range(3)] for a,s in enumerate(ARMS)}
            summary[name]=part
        results[panel]=summary
    return results

def diagnose(workers=14):
    end=R/"results_seal.json"
    with worker_lock(R/".lock"):
        if end.exists():check(end);return
        design=R/"design.json"
        for p in (OUT/"results_seal.json",OUT/"audit_seal.json"):check(p)
        seal(design,[ROOT/"DIAGNOSTICO_D.md",ROOT/"diagnostic63.py",OUT/"results_seal.json",OUT/"audit_seal.json",ROOT/"stats63.py"])
        n=load_json(OUT/"allocation.json")["n"]
        jobs=[(p,i) for i in range(n) for p in PANELS]
        for fn,kind in ((develop,"traces"),(examine,"scores")):
            label=R/(kind+".json")
            if not label.exists():
                start=perf_counter()
                with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context("fork")) as pool:
                    for _ in pool.map(fn,jobs):pass
                timer=R/(kind+"_cost.json")
                save_json(timer,dict(wall_s=perf_counter()-start,workers=workers))
                sources=[design,timer,*(item(p,i,kind) for p,i in jobs)]
                if kind=="scores":sources.extend((R/"traces.json",OUT/"confirm_scores.json"))
                seal(label,sources)
            check(label)
        path=R/"results.json"
        save_json(path,dict(exploratory=True,lives=2*n,panels=analyze(n)))
        seal(end,[R/"scores.json",path,ROOT/"diagnostic63.py"])
        print("Diagnóstico de transferencia completado.",flush=True)

if __name__=="__main__":diagnose()
