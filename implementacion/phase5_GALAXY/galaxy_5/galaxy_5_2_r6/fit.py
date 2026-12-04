import time

import torch
from torch.nn import functional as F

import arena as old
from channels import OUT, episodes, seed
from native import Route
from experiment import get_group
from neurodev_galaxy2.durability import load_checkpoint, save_checkpoint
from training import Ensemble, assign


def cohort(name):
    if name=="fresh":
        return [f"R6_new_{i:02d}" for i in range(24)]
    if name=="inherited":
        return [f"R5_eval_{i:02d}" for i in range(24) if i%4<2]
    raise ValueError(name)


def stored(key):
    return load_checkpoint(OUT/"fits"/key/"model.json",device=torch.device("cpu"))


def minibatches(ids,task,steps,device):
    panels={}
    for delay in ((0,) if task=="A" else (1,2)):
        rows=[]
        for rid in ids:
            if task=="A":
                data=old.anchor(rid,"train")
            elif task in ("SET","warm"):
                data=old.episodes(rid,"fit","SET" if task=="SET" else "known",delay,1024)
            else:
                data=episodes(rid,"fit","known",delay,1024)[:2]
            rows.append(data)
        panels[delay]=tuple(torch.stack(col).to(device) for col in zip(*rows))
    streams=[]
    for rid in ids:
        rng=torch.Generator().manual_seed(seed(rid,task,"batch"))
        if task=="A":
            ix=torch.randint(panels[0][0].shape[1],(steps,64),generator=rng)
        else:
            ix=2*torch.randint(1024,(steps,32),generator=rng)
            ix=torch.stack((ix,ix+1),-1).flatten(1)
        streams.append(ix)
    return panels,torch.stack(streams).to(device)


def fit(models,ids,task,steps,key,device):
    folder=OUT/"fits"/key
    final=folder/"model.json"
    if final.exists():
        return assign(models,stored(key)["states"])
    ensemble=Ensemble(models,device)
    active=[p for p in ensemble.p.values() if p.requires_grad]
    optimizer=torch.optim.AdamW(active,lr=.0015 if task=="A" else .003,weight_decay=.00008,foreach=False)
    panels,batches=minibatches(ids,task,steps,device)
    idx=torch.arange(len(ids),device=device)[:,None]
    progress=folder/"progress.json"
    first=0
    seconds=0.
    if progress.exists():
        ck=load_checkpoint(progress,device=torch.device(device))
        assert (ck["ids"],ck["task"],ck["steps"])==(ids,task,steps)
        first,seconds=ck["step"],ck["seconds"]
        with torch.no_grad():
            for k,v in ensemble.p.items():
                v.copy_(ck["weights"][k])
        optimizer.load_state_dict(ck["optimizer"])
    start=time.perf_counter()
    for step in range(first,steps):
        x,y=panels[0 if task=="A" else 1+step%2]
        ix=batches[:,step]
        x,y=x[idx,ix],y[idx,ix]
        optimizer.zero_grad(set_to_none=True)
        logits,_,_=ensemble.run(x)
        loss=F.cross_entropy(logits.flatten(0,1),y.flatten(),reduction="none").reshape(len(ids),-1).mean(1)
        loss.sum().backward()
        grads=[p.grad for p in active if p.grad is not None]
        norm=torch.stack([g.reshape(len(ids),-1).square().sum(1) for g in grads]).sum(0).sqrt()
        if not torch.isfinite(loss).all() or not torch.isfinite(norm).all():
            raise FloatingPointError((key,step))
        clip=(3/(norm+1e-6)).clamp(max=1)
        for grad in grads:
            grad.mul_(clip.reshape(-1,*([1]*(grad.ndim-1))))
        optimizer.step()
        if (step+1)%128==0:
            save_checkpoint(progress,dict(ids=ids,task=task,steps=steps,step=step+1,
                weights={k:v.detach() for k,v in ensemble.p.items()},optimizer=optimizer.state_dict(),
                seconds=seconds+time.perf_counter()-start))
    states=ensemble.states()
    save_checkpoint(final,dict(states=states,ids=ids,task=task,steps=steps,seconds=seconds+time.perf_counter()-start))
    return assign(models,states)


def founders(name,g,library,selected,device,*,restore=False):
    # Cohorts are sized to reuse each original R5 group or one independent fresh group.
    if name=="inherited":
        ids,a,s,grid,_=get_group(g,library)
        return ids[:2],a[:2],s[:2],[grid[3],grid[7]]
    ids=cohort(name)[4*g:4*g+4]
    def run(models,task,steps):
        key=f"fresh_{g}_{task}"
        if restore:
            return assign(models,stored(key)["states"])
        return fit(models,ids,task,steps,key,device)
    a=run([Route(r,"A") for r in ids],"A",256)
    s=run([Route(r,"SET",library[0]["row"],parent=m) for r,m in zip(ids,a)],"SET",512)
    grid=run([Route(r,"GRID",selected,"both",parent=m) for r,m in zip(ids,a)],"warm",1024)
    return ids,a,s,grid
