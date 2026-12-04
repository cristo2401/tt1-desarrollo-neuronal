"""Train new local sensory families; score held-out raw IDs only after autonomous decisions are sealed."""
from time import perf_counter, process_time
import argparse
import numpy as np
import torch
from base63 import OUT, PANELS, PILOT, PREV, ROOT, rng, npz
from arena_r9 import features
from campaign_r8 import seal
from common53 import ROOT as NATIVE_ROOT, check
from neurodev_galaxy2.durability import load_checkpoint, load_json, save_checkpoint, save_json, worker_lock
from sensor_entry53 import ReproducibleReader
from sensors53 import DATA, DOMAINS, NATIVE, UPDATES, dataset, summaries
from sensors62 import FAMILIES, partition as previous_partition
from train_r12 import configure

def splits(k,y,old):
    previous=previous_partition(k,y,old)
    by_set={p:[] for p in (PILOT,*PANELS)}
    for c in range(len(NATIVE[k])):
        ix=previous["fit"]
        cells=rng("exams",k,c).permutation(ix[y[ix]==c])
        m=len(cells)//5
        if m<1: raise ValueError("Insufficient native class coverage")
        for panel,part in zip(by_set,(cells[:m],cells[m:3*m],cells[3*m:]),strict=True):
            by_set[panel].extend(part)
    excluded=np.concatenate((previous["fit"],previous["experience_piloto"],previous["lesson_piloto"]))
    groups={"fit":np.setdiff1d(old["fit"],excluded)}
    for p,ids in by_set.items():
        base=p.removeprefix("63_")
        groups["judge_"+p]=np.sort(ids)
        for role in ("experience","lesson"):
            groups[role+"_"+p]=previous[role+"_"+base]
    all_ids=np.concatenate(list(groups.values()))
    assert len(np.unique(all_ids))==len(all_ids)
    for ids in groups.values(): assert len(np.unique(y[ids]))==len(NATIVE[k])
    return groups

def path(panel,life,k,family,role):
    ext=".json" if role=="weights" else ".npz"
    return OUT/"sensors"/role/f"{panel}_{life:03}_{family}_{k}{ext}"

def fit(train,y,k,identity,device,private):
    p,i,family=identity
    dest=path(p,i,k,family,"weights")
    rnd=rng("sensor",p,i,k,family)
    torch.manual_seed(int(rnd.integers(2**31)))
    model=ReproducibleReader(DOMAINS[k],len(NATIVE[k])).to(device)
    if dest.exists():
        saved=load_checkpoint(dest,device=device)
        assert saved["identity"]==[p,i,family,k]
        model.load_state_dict(saved["state"])
        return model.eval()
    if private: raise ValueError("Unfitted reader at exam")
    opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.01)
    labels=torch.as_tensor(y,device=device)
    groups=[np.flatnonzero(y==c) for c in range(len(NATIVE[k]))]
    for _ in range(UPDATES):
        classes=rnd.integers(len(groups),size=96)
        chosen=np.empty(96,dtype=int)
        for c,indices in enumerate(groups):
            mask=classes==c
            chosen[mask]=rnd.choice(indices,mask.sum())
        loss=torch.nn.functional.cross_entropy(model(train[chosen].float()),labels[chosen])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    save_checkpoint(dest,dict(identity=[p,i,family,k],updates=UPDATES,state={s:v.detach().cpu() for s,v in model.state_dict().items()}))
    return model.eval()

def encode(stage,private):
    panels=(PILOT,) if stage=="pilot" else PANELS
    n=8 if stage=="pilot" else load_json(OUT/"allocation.json")["n"]
    home=OUT/"sensors"
    end=home/f"{stage}_{'judge' if private else 'public'}.json"
    with worker_lock(home/".lock"):
        if end.exists(): check(end); return
        source=home/"design.json"
        seal(source,[ROOT/"sensors63.py",ROOT/"SENSORES.md",ROOT/"base63.py",PREV/"sensors62.py",
                     NATIVE_ROOT/"sensors53.py",NATIVE_ROOT/"sensor_entry53.py",*(DATA/d/"manifest.json" for d in DOMAINS)])
        files=[source]
        if stage=="confirm":
            check(OUT/"allocation_seal.json")
            files.append(OUT/"allocation_seal.json")
        if private:
            for parent in (OUT/f"{stage}_autonomy.json",home/f"{stage}_public.json"):
                check(parent); files.append(parent)
        device=torch.device(configure())
        clock,cpu=perf_counter(),process_time()
        times,counts={},{}
        for k,domain in enumerate(DOMAINS):
            then=perf_counter()
            raw,y,old=dataset(k)
            g=splits(k,y,old)
            counts[domain]={s:len(v) for s,v in g.items()}
            train=None if private else raw[g["fit"]].to(device)
            for p in panels:
                roles=("judge",) if private else ("experience","lesson")
                keys={s:g[s+"_"+p] for s in roles}
                blocks={s:raw[ix].to(device) for s,ix in keys.items()}
                for i in range(n):
                    for f in (("alumno",) if private else FAMILIES):
                        weights=path(p,i,k,f,"weights")
                        outputs={s:path(p,i,k,f,s) for s in roles}
                        if not all(a.exists() for a in outputs.values()):
                            model=fit(train,y[g["fit"]],k,(p,i,f),device,private)
                            for s,dest in outputs.items():
                                if not dest.exists():
                                    ix=keys[s]
                                    npz(dest,prob=summaries(model,blocks[s]).numpy(),native=y[ix],ids=ix)
                        files.extend((weights,weights.parent/load_json(weights)["blob"],*outputs.values()))
            if device.type=="cuda": torch.cuda.synchronize()
            times[domain]=perf_counter()-then
            print(stage,"juez" if private else "lectores",domain,round(times[domain],1),flush=True)
        cost=end.with_name(end.stem+"_cost.json")
        save_json(cost,dict(wall_s=perf_counter()-clock,cpu_s=process_time()-cpu,domain_s=times,n=n,
                           gpu=torch.cuda.get_device_name() if device.type=="cuda" else None,counts=counts))
        seal(end,[*files,cost])

def bank(panel,life,k,family,role):
    with np.load(path(panel,life,k,family,role),allow_pickle=False) as f:
        p,y,ids=f["prob"],f["native"],f["ids"]
    codes=2*((np.arange(p.shape[1])[:,None]>>np.arange(3))&1)-1
    return features(*(p@codes).T),p,y,ids

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("pilot","confirm"))
    parser.add_argument("--private",action="store_true")
    args=parser.parse_args()
    encode(args.stage,args.private)
