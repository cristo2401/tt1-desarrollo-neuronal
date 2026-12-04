"""Cross local/effective content with scalar/product encoding on the registered B5 twins."""
import argparse,json
from dataclasses import replace
from time import perf_counter
import numpy as np
from base64tt import OUT,ROOT,PANELS,addr,npz,rng
from birth64 import choose,newborn
from campaign_r8 import seal
from common53 import check
from ecology64 import Habitat
from engram61 import Writer
from experiment import sha
from grade61 import balanced_scores
from life53 import Learner
from neurodev_galaxy2.durability import load_json,save_json,worker_lock
from refine61 import write_packet
from risk53 import policy
from run60 import parallel
from sensors53 import ARITY
from sensors64 import bank
from stats64 import vector,interval

HOME_F=OUT/"formats"
CONTENTS=("local","efectiva")
CODECS=("product","fixed1")
PICKS=("eleccion","azar","ultima")
def path(stage,p,i):return HOME_F/stage/f"{p}_{i:03}.npz"

def produce(job):
    p,i=job;dest=path("public",p,i)
    if dest.exists():return
    world=Habitat(p,i,birth=True)
    with np.load(addr("traces",p,i,".npz")) as f:records=json.loads(f["checkpoints"].tobytes())
    results=[];ledgers=[];payloads=[]
    for cap in (1,2):
        m=Learner("paired",cap);libraries=[[] for _ in range(4)]
        for turn in range(3):
            order=rng("parental life",p,i,turn).permutation(4)
            for pos,k0 in enumerate(order):
                k=int(k0);d=world.data["alumno",k];t=2*k
                m.encounter(world.visit("alumno",k,"parent cycle",turn,pos),4*turn+pos,"inferred",policy(),False)
                branch=m.body.heads[0].routes.get(m.router.resolve(k,d.signature,False))
                local=np.zeros((2,8)) if branch is None else np.stack([h.weights(branch) for h in m.body.heads])
                effective=world.weight(m,"alumno",k)
                writer=Writer(local,1<<t,t,k,np.empty((0,8)),np.empty((0,2)),np.empty(0,dtype=int))
                grid=[[write_packet(replace(writer,local=w),codec) for codec in CODECS] for w in (local,effective)]
                ref=records[(cap-1)*4+k]["library"][turn]
                assert grid[0][0].hex()==ref[0] and grid[1][1].hex()==ref[1]
                assert effective.astype("<f8").tobytes()==bytes.fromhex(ref[2])[4:]
                libraries[k].append(grid)
        for k,library in enumerate(libraries):
            weights=np.empty((2,2,3,2,8));ids=np.empty((2,2,3),int);sent=np.empty((2,2,3,12),"u1")
            random=int(rng("uniform homologous",p,i,k,cap).integers(3))
            for content in range(2):
                for codec in range(2):
                    choices=[v[content][codec] for v in library]
                    selected,_=choose(world,k,cap,choices)
                    for a,idx in enumerate((selected,random,2)):
                        ids[content,codec,a]=idx;packet=choices[idx]
                        sent[content,codec,a]=np.frombuffer(packet,"u1")
                        weights[content,codec,a]=world.weight(newborn(world,k,cap,packet),"alumno",k)
            results.append(weights);ledgers.append(ids);payloads.append(sent)
    npz(dest,weights=results,indices=ledgers,packets=payloads)

def score(job):
    p,i=job;dest=path("grades",p,i)
    if dest.exists():return
    meta=load_json(addr("traces",p,i));world=Habitat(p,i,birth=True)
    with np.load(path("public",p,i)) as f:w=f["weights"]
    with np.load(addr("scores",p,i,".npz")) as f:official=f["before"]
    acc=[]
    for j,c in enumerate(meta["cases"]):
        k=c["k"];x,_,native,_=bank(p,i,k,"alumno","judge")
        table=balanced_scores(w[j],x,world.maps[world.tasks[k]][native],ARITY[k])
        np.testing.assert_allclose(table[0,0],official[j,[1,2,3],k],atol=2e-12,rtol=0)
        np.testing.assert_allclose(table[1,1,[0,2]],official[j,[4,5],k],atol=2e-12,rtol=0)
        acc.append(table)
    npz(dest,acc=acc)

def analyze(panel,n):
    panels={}
    for i in range(n):
        with np.load(path("grades",panel,i)) as f:cv=f["acc"].mean(0)
        for a,pick in enumerate(PICKS):
            loc_p,loc_g=cv[0,:,a];eff_p,eff_g=cv[1,:,a]
            effects=dict(local_product=loc_p,local_fixed1=loc_g,efectiva_product=eff_p,efectiva_fixed1=eff_g,
                         contenido_product=eff_p-loc_p,contenido_fixed1=eff_g-loc_g,
                         codec_local=loc_p-loc_g,codec_efectiva=eff_p-eff_g,
                         contenido=((eff_p-loc_p)+(eff_g-loc_g))/2,codec=((loc_p-loc_g)+(eff_p-eff_g))/2,
                         interaccion=(eff_p-loc_p)-(eff_g-loc_g))
            for k,v in effects.items():panels.setdefault(pick+"_"+k,[]).append((i,v))
    return {k:interval(vector(data)) for k,data in panels.items()}

def run(workers):
    with worker_lock(HOME_F/".lock"):
        gate=HOME_F/"design.json";check(gate)
        code=HOME_F/"implementation.json";seal(code,[gate,ROOT/"formats64.py"])
        checkpoint=OUT/"birth_trajectories.json";check(checkpoint)
        n=load_json(OUT/"allocation.json")["n"]
        jobs=[(p,i) for i in range(n) for p in PANELS["birth"]]
        deps=[code,checkpoint,OUT/"sensors/birth_public.json"]
        for name,fn in (("public",produce),("grades",score)):
            end=HOME_F/(name+"_seal.json")
            if name=="grades":
                deps.extend([OUT/"sensors/birth_judge.json",OUT/"birth_scores.json"])
                for dependency in deps:check(dependency)
            if not end.exists():
                clock=perf_counter();parallel(fn,jobs,workers)
                cost=HOME_F/(name+"_cost.json");save_json(cost,dict(wall_s=perf_counter()-clock,workers=workers))
                seal(end,[*deps,cost,*(path(name,*job) for job in jobs)])
            check(end);deps=[end]
        end=HOME_F/"results_seal.json"
        if not end.exists():
            panels={p:analyze(p,n) for p in PANELS["birth"]}
            def material(key):
                return all(t[key]["mean"]>=.02 and t[key]["ci"][0]>0 for t in panels.values())
            f=HOME_F/"results.json"
            save_json(f,dict(panels=panels,n=n,material_content=material("eleccion_contenido"),
                             material_product=material("eleccion_codec"),shared_table_bytes=2048))
            seal(end,[f,*deps,gate,code])
        check(end)

if __name__=="__main__":
    args=argparse.ArgumentParser();args.add_argument("--workers",type=int,default=12)
    run(args.parse_args().workers)
