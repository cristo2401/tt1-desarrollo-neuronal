"""Check native inference, physical lesions, actual queries, packets, descent and provenance."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from time import perf_counter
import numpy as np
from base64tt import ROOT,OUT,PANELS,addr
from anatomy53 import CODES
from birth64 import NAMES as BIRTH,newborn,choose,archive,policies
from campaign_r8 import seal
from common53 import check
from ecology63 import novel_maps,stream_spec,structure,interference,transfer_visit
from ecology64 import Habitat,native_transfer
from experiment import sha
from integration64 import ARMS,lesion,receive
from life53 import Learner,balanced
from neurodev_galaxy2.durability import load_json,save_json
from risk53 import policy
from sensors53 import ARITY,DOMAINS,dataset
from sensors64 import bank,partition
from stats64 import series,interval
from refine61 import tables

def near(x,y):
    np.testing.assert_allclose(x,y,atol=2e-12,rtol=0)

def native_score(m,world,k,test):
    d=world.data["alumno",k]
    tag=m.router.resolve(k,d.signature,False);x,y=test
    return float(balanced(m.body.prediction(tag,x,ARITY[k]),y,ARITY[k]))

def direct(w,x,y,k):
    # Independent native class codes and argmax, including ties.
    scores=(x[:,1,None]+x@np.asarray(w).T)@CODES[ARITY[k]].T
    return float(balanced(scores.argmax(1),y,ARITY[k]))

def one(job):
    p,i=job;birth="b5" in p
    # Only student inputs are made available to the independent reviewer.
    world=Habitat(p,i,birth=True);meta=load_json(addr("traces",p,i))
    exams=[];dn=[];tested=Counter(lives=1)
    for k,t in enumerate(world.tasks):
        x,_,native,ids=bank(p,i,k,"alumno","judge");mps=novel_maps(world,k)
        np.testing.assert_array_equal(mps,meta["maps"][k])
        prior={structure(g) for g in world.maps if len(g)==len(mps[0]) and len(np.unique(g))==ARITY[k]}
        assert not prior.intersection(map(structure,mps)) and structure(mps[0])!=structure(mps[1])
        exams.append((x,world.maps[t][native]));dn.append([z[native] for z in mps])
        for r in ("lesson","experience"):
            assert not np.intersect1d(ids,bank(p,i,k,"alumno",r)[3]).size
    with np.load(addr("traces",p,i,".npz")) as f:
        snapshots=json.loads(f["checkpoints"].tobytes())
        raw={s:f[s] for s in f.files if s!="checkpoints"}
    with np.load(addr("scores",p,i,".npz")) as f:g={s:f[s] for s in f.files}
    parents={};libraries={};hist={}
    for j,(c,saved) in enumerate(zip(meta["cases"],snapshots,strict=True)):
        k,cap=c["k"],c["cap"];spec=stream_spec(world,k,cap,"lesionado");d=world.data["alumno",k]
        groups=[raw[s][j].ravel() for s in ("d_support","d_bank")]
        assert len(np.unique(np.concatenate(groups)))==104
        assert len(np.unique(raw["d_current"][j].ravel()[:64]))==64
        assert set(raw["d_current"][j].ravel())<=set(groups[1])
        x,_=exams[k]
        if birth:
            packets=[bytes.fromhex(v) for v in saved["transmitted"]]
            lib=[[bytes.fromhex(v) for v in row] for row in saved["library"]]
            assert list(map(len,packets))==[12,12,12,12,12,12,132]
            a,_=choose(world,k,cap,[row[0] for row in lib]);b,_=choose(world,k,cap,[row[1] for row in lib])
            assert packets==[bytes(12),lib[a][0],lib[c["random"]][0],lib[-1][0],lib[b][1],lib[-1][1],lib[-1][2]]
            if i==0:
                if cap not in libraries:libraries[cap]=archive(world,cap)
                ll,par=libraries[cap]
                assert ll[k]==[tuple(row) for row in lib] and par==meta["parent_checkpoints"][cap-1]
                for z,policy_ in enumerate(policies()[0]):
                    if (cap,z) not in hist:hist[cap,z]=world.history("paired",cap,policy_)
                    state,actions=hist[cap,z]
                    assert actions==c["gene_actions"][z]
                    D,post,plans=native_transfer(world,k,state,spec,novel_maps(world,k),8,policy_)
                    near(D,raw["geneD"][j,z]);near(post,raw["genePost"][j,z]);assert plans==c["gene_D"][z]
                    tested["replicated_genotype_paths"]+=1
            for z,packet in enumerate(packets):
                child=newborn(world,k,cap,packet)
                assert not child.rows and child.total==0 and len(child.router.prototypes)==1
                near(native_score(child,world,k,exams[k]),g["before"][j,z,k])
                for q in range(2):
                    near(direct(raw["D"][j,z,q,3],x,dn[k][q],k),g["D"][j,z,q,3])
                tested["audited_births"]+=1
            continue
        assert c["eligible"] and c["anchor"]+1e-12>=1/ARITY[k]+.10 and c["drop"]+1e-12>=.10
        null=Learner.restore(saved["bare"]);near(world.world_weights(null),raw["bare"][j])
        assert null.body.heads[0].routes.get(c["tag"]) is None
        if i==0:
            key=(c["method"],cap)
            if key not in parents:parents[key]=world.history(*key)[0]
            data,evidence=lesion(world,k,cap,parents[key]);bare,before,weights,packets=data
            assert bare==saved["bare"];near(before,raw["before"][j]);near(weights,raw["bare"][j])
            tested["replicated_lesions"]+=1
        allids=np.concatenate([*groups,raw["pool"][j].ravel(),raw["support"][j].ravel()])
        assert len(np.unique(allids))==272
        ids=raw["pool"][j]
        for z,(name,codec,arm) in enumerate(ARMS):
            packet=raw["packets"][j,z].tobytes();assert len(packet)==12
            restored=receive(saved["bare"],packet,codec,c["tag"],c["branch"])
            near(native_score(restored,world,k,exams[k]),g["curve"][j,z,0])
            m=Learner.restore(saved["withdrawal"][name])
            assert set(m.snapshot())=={"body","method","router","total","replay"} and len(m.rows)==48
            near(native_score(m,world,k,exams[k]),g["curve"][j,z,-1])
            query=raw["query"][j,z];order=raw["order"][j,z]
            mask=query>=0;assert np.all(mask==mask[:,:,:1])
            np.testing.assert_array_equal(query[mask],ids[mask])
            expected=(0,)*6 if arm=="autonomo" or c["assignment"]["random"] is None else ((24,)*6 if arm=="constante" else (24,24,12,0,12,0))
            np.testing.assert_array_equal(mask.sum((1,2)),expected)
            labels=d.ly[spec["groups"]]
            assert (np.diff(np.sort(order,axis=-1),axis=-1)>0).all()
            np.testing.assert_array_equal(np.take_along_axis(labels,order,axis=2),labels[:,:,:8])
            for q in range(2):
                near(direct(raw["D"][j,z,q,3],x,dn[k][q],k),g["D"][j,z,q,3])
                for u,(xs,ys) in enumerate(exams):
                    near(direct(raw["post"][j,z,q,u],xs,ys,u),g["post"][j,z,q,u])
            if name=="h1" and i==0:
                for n,visit in enumerate(interference(world,k,spec)):
                    m.encounter(visit,13+n,"inferred",policy(),False)
                    near(world.world_weights(m),raw["world"][j,z,n+1])
                D,post,_=native_transfer(world,k,m.snapshot(),spec,novel_maps(world,k),17)
                near(D,raw["D"][j,z]);near(post,raw["post"][j,z]);tested["replicated_withdrawals"]+=1
            tested["audited_lesion_twins"]+=1;tested["actual_queries"]+=int(mask.sum())
        if c["method"]=="paired":
            slots=raw["slots"][j]
            assert np.all(slots[:,0]==0) and np.all(slots[:,3]==8) and np.array_equal(slots[:,1],slots[:,2]) and np.all(slots[:,1]<=4)
            near(raw["rD"][j,:,0],raw["D"][j,3]);near(raw["rPost"][j,:,0],raw["post"][j,3])
            tested["matched_replay_trials"]+=2
    return tested

def verify():
    for stage in ("pilot","confirm","birth"):
        if stage=="birth" and not load_json(OUT/"integration_results.json")["birth_gate"]:continue
        for f in (OUT/f"sensors/{stage}_public.json",OUT/f"{stage}_trajectories.json",OUT/f"sensors/{stage}_judge.json",OUT/f"{stage}_scores.json"):check(f)
    for f in ("design","allocation_seal","integration_results_seal","audit_seal"):check(OUT/(f+".json"))
    if load_json(OUT/"integration_results.json")["birth_gate"]:check(OUT/"birth_results_seal.json")
    if (OUT/"delivery_seal.json").exists():check(OUT/"delivery_seal.json")
    print("Integridad de los archivos y resultados verificada.",flush=True)

def audit(workers):
    end=OUT/"audit_seal.json"
    if end.exists():verify();return
    start=perf_counter();n=load_json(OUT/"allocation.json")["n"]
    birth=load_json(OUT/"integration_results.json")["birth_gate"]
    stages=("pilot","confirm","birth") if birth else ("pilot","confirm")
    deps=[OUT/"design.json",OUT/"allocation_seal.json",OUT/"integration_results_seal.json",ROOT/"audit64.py"]
    if birth:deps.append(OUT/"birth_results_seal.json")
    raw_counts={}
    for k,d in enumerate(DOMAINS):
        _,y,old=dataset(k);s=partition(k,y,old)
        raw_counts[d]={p:len(s["judge_"+p]) for stage in stages for p in PANELS[stage]}
    f=ROOT.parent/"phase6_1/artifacts/example/product.f32"
    assert f.read_bytes()==tables()["product"].astype("<f4").tobytes() and f.stat().st_size==2048
    total=Counter()
    jobs=[(p,i) for stage in stages for i in range(8 if stage=="pilot" else n) for p in PANELS[stage]]
    for stage in stages:
        for p in PANELS[stage]:
            if stage!="pilot":
                results=load_json(OUT/("birth_results.json" if stage=="birth" else "integration_results.json"))["panels"][p]
                vals,counts,queries=series(p,n)
                assert counts==results["counts"] and queries==results["queries"]
                for key in (("birth_eng_elegido_vs_eng_azar","birth_eng_elegido_vs_neutro") if stage=="birth" else ("interaction","arrival")):
                    assert interval(vals[key])==results["estimates"][key]
        deps.extend([OUT/f"{stage}_scores.json",OUT/f"{stage}_trajectories.json"])
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context("fork")) as pool:
        for counts in pool.map(one,jobs,chunksize=1):total.update(counts)
    path=OUT/"audit.json";save_json(path,dict(counts=dict(total),raw_exams=raw_counts,wall_s=perf_counter()-start,workers=workers))
    seal(end,[path,*deps])
    verify()
