"""Prospective, fixed 32-example teaching trial on two new panels."""
import argparse
import json
import subprocess
import sys
from time import perf_counter, process_time
import numpy as np
from base62 import OUT, ROOT, npz
from campaign_r8 import seal
from common53 import check
from ecology62 import World, assign, mentors
from experiment import sha
from grade61 import balanced_scores
from life53 import Learner, rules
from neurodev_galaxy2.durability import load_json, save_json, worker_lock
from run60 import parallel
from sensors53 import ARITY, DOMAINS
from sensors62 import bank
from short_sensors62 import R, N, P
from stats62 import TYPES, summarize
from teach62 import Lesson, withdraw

ARMS=("uniforme","uniforme_prob","adaptativo","adaptativo_prob","permutado")
JOBS=[(p,i) for i in range(N) for p in P]

def path(kind,p,i,ext=".json"):
    return R/kind/f"{p}_{i:03}{ext}"

def run_trial(job):
    p,i=job
    dest=path("traces",p,i)
    if dest.exists():
        assert load_json(dest)["hash"]==sha(dest.with_suffix(".npz"))
        return
    clock,cpu=perf_counter(),process_time()
    world=World(p,i)
    choice=load_json(OUT/"choice.json")
    parents={cap:world.parent(cap,"alumno") for cap in (1,2)}
    rows,examined,states,mentors_state=[],[],[],[]
    curves,weights,pools,orders=[],[],[],[]
    for k in range(4):
        donors=mentors(world,k)
        mentors_state.append([q["snapshot"] for q in donors])
        for cap in (1,2):
            for status in TYPES:
                start,e=world.pupil(k,cap,"alumno",parents[cap] if status=="lesionado" else None)
                examined.append(dict(k=k,capacity=cap,status=status,selected=start is not None,**e))
                if start is None: continue
                pupil=Learner.restore(start)
                binding=assign(world,k,cap,status,pupil,donors)
                j=binding["random"]
                teacher=donors[j] if j is not None else None
                spec=Lesson(world,k,cap,status,choice["temperature"],choice["entropy"][k])
                spec.pool=spec.pool[:2]
                spec.draw=spec.draw[:2]
                spec.retain=spec.retain[:32]
                hard=spec.teach(start,None,"uniform","hard")
                if teacher is None:
                    outcomes=[hard]*len(ARMS)
                else:
                    adapt=spec.teach(start,teacher,"adaptive","hard")
                    outcomes=[hard,spec.teach(start,teacher,"uniform","prob",hard["order"]),adapt,
                              spec.teach(start,teacher,"adaptive","prob",adapt["order"]),
                              spec.teach(start,teacher,"adaptive","perm",adapt["order"])]
                done={}
                for b in outcomes:
                    if id(b) not in done: done[id(b)]=withdraw(b["snap"],world,spec.visits)
                heads=pupil.body.heads[0]
                branch=heads.routes[e["tag"]]
                surviving=[]
                aweights=[];endings=[]
                for b in outcomes:
                    after,final,_=done[id(b)]
                    aweights.append(np.concatenate([world.world_weights(pupil)[None],after]))
                    endings.append(final)
                    head=final["body"][0]
                    serving=head["routes"].get(str(e["tag"]))==branch
                    surviving.append({"serving":serving,"resident":str(branch) in head["live"],
                                      "archived":str(branch) in head["cold"]})
                states.append(dict(initial=start,immediate=[b["snap"] for b in outcomes],final=endings))
                rows.append(dict(k=k,capacity=cap,status=status,assignment=binding,survival=surviving,evidence=e,
                                 interference=spec.foreign_domains,teacher_qual=[v["qual"] for v in donors]))
                curves.append(np.stack([b["curve"] for b in outcomes]));weights.append(np.stack(aweights))
                pools.append(world.data["alumno",k].lids[spec.pool])
                orders.append(np.stack([b["order"] for b in outcomes]))
    raw=json.dumps(dict(mentors=mentors_state,cases=states),separators=(",",":"),allow_nan=False).encode()
    npz(dest.with_suffix(".npz"),world=np.stack(weights),curve=np.stack(curves),order=np.asarray(orders,dtype="u1"),
        pool=np.stack(pools),checkpoints=np.frombuffer(raw,"u1"))
    save_json(dest,dict(panel=p,life=i,cases=rows,examined=examined,tasks=world.tasks,arms=ARMS,
                        hash=sha(dest.with_suffix(".npz")),cpu_s=process_time()-cpu,wall_s=perf_counter()-clock))

def grade_trial(job):
    p,i=job
    dest=path("scores",p,i)
    if dest.exists():
        assert load_json(dest)["hash"]==sha(dest.with_suffix(".npz"))
        return
    src=path("traces",p,i)
    meta=load_json(src)
    assert meta["hash"]==sha(src.with_suffix(".npz"))
    tables=[]
    for k,t in enumerate(meta["tasks"]):
        x,_,native,ids=bank(p,i,"alumno",k,"judge")
        for role in ("experience","lesson"):
            assert not np.intersect1d(bank(p,i,"alumno",k,role)[3],ids).size
        tables.append((x,rules(p,620000+i)[0][t][native],ARITY[k]))
    with np.load(src.with_suffix(".npz"),allow_pickle=False) as data:
        w,curve=data["world"],data["curve"]
    scores=np.stack([balanced_scores(w[:,:,:,k],*tables[k]) for k in range(4)],axis=-1)
    a=np.stack([balanced_scores(curve[j],*tables[c["k"]]) for j,c in enumerate(meta["cases"])])
    k=[c["k"] for c in meta["cases"]]
    np.testing.assert_allclose(a[:,:,-1],scores[np.arange(len(k)),:,1,k],atol=1e-12)
    npz(dest.with_suffix(".npz"),world=scores,curve=a)
    save_json(dest,dict(panel=p,life=i,hash=sha(dest.with_suffix(".npz")),trace_sha=meta["hash"]))

def analyze():
    results={}
    for p in P:
        rows=[]
        for i in range(N):
            meta=load_json(path("traces",p,i))
            with np.load(path("scores",p,i,".npz"),allow_pickle=False) as f: w=f["world"]
            for j,c in enumerate(meta["cases"]):
                other=np.delete(w[j],c["k"],axis=-1)
                rows.append(dict(**c,life=i,A=w[j,:,:,c["k"]],others=other.mean(-1),worst=other.min(-1)))
        data={}
        for s,group,two in [("conjunto",rows,True),*((t,[c for c in rows if c["status"]==t],False) for t in TYPES)]:
            out={}
            for m in ("A","others","worst"):
                out[m]=[summarize(group,lambda c,t=t:c[m][3,t]-c[m][0,t],two) for t in range(6)]
            for j,arm in enumerate(ARMS):
                out[arm]=[summarize(group,lambda c,t=t:c["A"][j,t],two) for t in range(6)]
            for lab,fn in (("curriculo",lambda a:(a[2]-a[0]+a[3]-a[1])/2),
                           ("probabilidades",lambda a:(a[1]-a[0]+a[3]-a[2])/2),
                           ("alineado_vs_permutado",lambda a:a[3]-a[4])):
                out[lab]=[summarize(group,lambda c,t=t:fn(c["A"][:,t]),two) for t in (1,5)]
            data[s]=out
        data["cobertura"]={s:sum(c["status"]==s for c in rows) for s in TYPES}
        data["cobertura"]["profesor"]=sum(c["assignment"]["random"] is not None for c in rows)
        data["cobertura"]["sin_mentor"]=sum(c["assignment"]["random"] is None for c in rows)
        data["dominios"]={d:summarize([c for c in rows if c["k"]==k],lambda c:c["A"][3,-1]-c["A"][0,-1]) for k,d in enumerate(DOMAINS)}
        data["rama_original_sigue_sirviendo"]={ARMS[j]:summarize(rows,lambda c,j=j:float(c["survival"][j]["serving"]),True) for j in (0,3)}
        gain=data["conjunto"]["A"][-1];others=data["conjunto"]["others"][-1]
        data["criterios"]=dict(material=gain["mean"]>=.02,positivo=gain["ci"][0]>0,colateral=others["ci"][0]>-.02)
        results[p]=data
    file=R/"results.json"
    save_json(file,dict(panels=results,replicates=all(all(v["criterios"].values()) for v in results.values())))
    seal(R/"results_seal.json",[file,R/"scores.json",ROOT/"short62.py",ROOT/"stats62.py"])

def drive():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",nargs="?",choices=["all","verify","audit"],default="all")
    args=parser.parse_args()
    if args.stage=="verify":
        for label in ("reader_design","public_readers","design","trajectories","judge_readers","scores","results_seal","audit_seal"):
            check(R/(label+".json"))
        print("Integridad de 6.2-R1 verificada.")
        return
    with worker_lock(R/".run.lock"):
        if args.stage=="all":
            subprocess.run([sys.executable,"-B",str(ROOT/"short_sensors62.py")],check=True)
            design=R/"design.json"
            seal(design,[R/"public_readers.json",ROOT/"POCOS_EJEMPLOS.md",ROOT/"short62.py",ROOT/"short_sensors62.py",
                         ROOT/"teach62.py",ROOT/"ecology62.py",ROOT/"stats62.py",ROOT/"refinar.sh",OUT/"choice_seal.json",OUT/"results_seal.json"])
            for stage,func,folder in (("trajectories",run_trial,"traces"),("scores",grade_trial,"scores")):
                dest=R/(stage+".json")
                if stage=="scores":
                    subprocess.run([sys.executable,"-B",str(ROOT/"short_sensors62.py"),"--private"],check=True)
                if not dest.exists():
                    clock=perf_counter()
                    parallel(func,JOBS,16)
                    cost=R/(stage+"_cost.json")
                    save_json(cost,{"wall_s":perf_counter()-clock,"workers":16})
                    parents=[design,cost,*(path(folder,p,i,ext) for p,i in JOBS for ext in (".json",".npz"))]
                    if stage=="scores": parents.extend((R/"trajectories.json",R/"judge_readers.json"))
                    seal(dest,parents)
                check(dest)
                print("R1",stage,len(JOBS),flush=True)
            if not (R/"results_seal.json").exists(): analyze()
        from short_audit62 import audit
        audit()

if __name__=="__main__": drive()
