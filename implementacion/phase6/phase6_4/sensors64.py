"""New sensory interfaces and five segregated, retrospectively opened exams."""
import argparse
from time import perf_counter,process_time
import numpy as np
import torch
from base64tt import OUT,PREV,ROOT,PANELS,rng,npz
from arena_r9 import features
from campaign_r8 import seal
from common53 import check
from neurodev_galaxy2.durability import load_json,save_json,load_checkpoint,save_checkpoint,worker_lock
from sensor_entry53 import ReproducibleReader
from sensors53 import DATA,DOMAINS,NATIVE,UPDATES,dataset,summaries
from sensors63 import splits as previous
from train_r12 import configure

def partition(k,y,old):
    s=previous(k,y,old)
    g={"fit":s["fit"],"experience_64_piloto":s["experience_63_piloto"],"lesson_64_piloto":s["lesson_63_piloto"]}
    panels=sum(PANELS.values(),())
    exams={p:[] for p in panels}
    histories=[[],[]]
    for c in range(len(NATIVE[k])):
        remainder=[]
        for j,p in enumerate(("principal","replica")):
            ids=s["experience_63_"+p]
            v=rng("raw roles",k,p,c).permutation(ids[y[ids]==c])
            cut=len(v)//2
            histories[j].extend(v[:cut]);remainder.extend(v[cut:])
        for p,rows in zip(panels,np.array_split(rng("judges",k,c).permutation(remainder),5),strict=True):
            exams[p].extend(rows)
    for p,q in exams.items():g["judge_"+p]=np.sort(q).astype("i8")
    for j,p in enumerate(("principal","replica")):
        for prefix in ("64_","64_b5_"):
            g["experience_"+prefix+p]=np.sort(histories[j]).astype("i8")
            g["lesson_"+prefix+p]=s["lesson_63_"+p]
    check_raw(g)
    return g

def check_raw(g):
    panels=sum(PANELS.values(),())
    exams=np.concatenate([g["judge_"+p] for p in panels])
    base=[g["fit"],*[g[r+"_"+p] for p in PANELS["pilot"]+PANELS["confirm"] for r in ("lesson","experience")]]
    unique=np.concatenate([*base,exams])
    assert len(unique)==len(np.unique(unique))
    for i,p in enumerate(PANELS["birth"]):
        for role in ("experience","lesson"):assert np.array_equal(g[role+"_"+p],g[role+"_"+PANELS["confirm"][i]])

def path(p,i,k,f,r):
    return OUT/"sensors"/r/f"{p}_{i:03}_{f}_{k}{'.json' if r=='weights' else '.npz'}"

def fit(k,p,i,family,x,labels,device,private):
    dest=path(p,i,k,family,"weights")
    r=rng("reader",k,p,i,family)
    torch.manual_seed(int(r.integers(2**31)))
    model=ReproducibleReader(DOMAINS[k],len(NATIVE[k])).to(device)
    if dest.exists():
        data=load_checkpoint(dest,device=device)
        assert data["identity"]==[p,i,family,k]
        model.load_state_dict(data["state"])
        return model.eval()
    if private:raise RuntimeError("No fitted reader for exam")
    opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.01)
    rows=[np.flatnonzero(labels==c) for c in range(len(NATIVE[k]))]
    y=torch.as_tensor(labels,device=device)
    for _ in range(UPDATES):
        groups=r.integers(len(rows),size=96);idx=np.empty(96,dtype=int)
        for c,indices in enumerate(rows):
            mask=groups==c
            idx[mask]=r.choice(indices,mask.sum())
        loss=torch.nn.functional.cross_entropy(model(x[idx].float()),y[idx])
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    save_checkpoint(dest,dict(identity=[p,i,family,k],state={s:v.detach().cpu() for s,v in model.state_dict().items()},updates=UPDATES))
    return model.eval()

def encode(stage,private):
    n=8 if stage=="pilot" else load_json(OUT/"allocation.json")["n"]
    home=OUT/"sensors"
    end=home/f"{stage}_{'judge' if private else 'public'}.json"
    with worker_lock(home/".lock"):
        if end.exists():check(end);return
        design=home/"design.json"
        seal(design,[ROOT/"SENSORES.md",ROOT/"sensors64.py",ROOT/"base64tt.py",PREV/"sensors63.py",
                     *[DATA/d/"manifest.json" for d in DOMAINS]])
        deps=[design]
        if stage!="pilot":
            check(OUT/"allocation_seal.json");deps.append(OUT/"allocation_seal.json")
        if stage=="birth":
            check(OUT/"integration_results_seal.json")
            if not load_json(OUT/"integration_results.json")["birth_gate"]:raise RuntimeError("B5 signal gate is closed")
            deps.append(OUT/"integration_results_seal.json")
        if private:
            for p in (OUT/f"{stage}_trajectories.json",home/f"{stage}_public.json"):check(p);deps.append(p)
        roles=("judge",) if private else ("experience","lesson")
        clock,cpu=perf_counter(),process_time()
        device=torch.device(configure());counts={}
        families=("alumno",) if private or stage=="birth" else ("alumno","externo")
        for k,domain in enumerate(DOMAINS):
            raw,y,old=dataset(k);g=partition(k,y,old)
            train=None if private else raw[g["fit"]].to(device)
            counts[domain]={s:len(v) for s,v in g.items()}
            for p in PANELS[stage]:
                indices={r:g[r+"_"+p] for r in roles}
                batch={r:raw[ix].to(device) for r,ix in indices.items()}
                for i in range(n):
                    for f in families:
                        weights=path(p,i,k,f,"weights")
                        targets={r:path(p,i,k,f,r) for r in roles}
                        if not all(v.is_file() for v in targets.values()):
                            model=fit(k,p,i,f,train,y[g["fit"]],device,private)
                            for r,filename in targets.items():
                                if not filename.exists():
                                    ix=indices[r]
                                    npz(filename,prob=summaries(model,batch[r]).numpy(),native=y[ix],ids=ix)
                        deps.extend((weights,weights.parent/load_json(weights)["blob"],*targets.values()))
            print(stage,"juez" if private else "lectores",domain,flush=True)
        if device.type=="cuda":torch.cuda.synchronize()
        cost=end.with_name(end.stem+"_cost.json")
        save_json(cost,dict(wall_s=perf_counter()-clock,cpu_s=process_time()-cpu,counts=counts,n=n,
                            models=n*len(PANELS[stage])*len(families)*4,gpu=torch.cuda.get_device_name() if device.type=="cuda" else None))
        seal(end,[*deps,cost])

def bank(panel,life,k,family,role):
    with np.load(path(panel,life,k,family,role),allow_pickle=False) as f:
        prob,y,ids=f["prob"],f["native"],f["ids"]
    codes=2*((np.arange(prob.shape[1])[:,None]>>np.arange(3))&1)-1
    return features(*(prob@codes).T),prob,y,ids

if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("stage",choices=PANELS)
    arg.add_argument("--private",action="store_true")
    args=arg.parse_args()
    encode(args.stage,args.private)
