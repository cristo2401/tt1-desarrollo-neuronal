import copy
import time

import torch
from torch.func import functional_call, stack_module_state, vmap
from torch.nn import functional as F

from arena import OUT, anchor, episodes, seed
from neurodev_galaxy2.durability import load_checkpoint, save_checkpoint, load_json, save_json


class Ensemble:
    def __init__(self,models,device):
        self.p,self.b=stack_module_state([m.to(device) for m in models])
        self.module=copy.deepcopy(models[0]).to("meta")
        self.n=len(models)

    def run(self,x,mode="native"):
        def member(p,b,sample):
            return functional_call(self.module,(p,b),(sample,mode))
        return vmap(member)(self.p,self.b,x)

    def states(self):
        return [{name:v[i].detach().cpu() for name,v in (self.p|self.b).items()} for i in range(self.n)]


def inputs(ids,task):
    data={}
    delays=(0,) if task=="A" else (1,2)
    for delay in delays:
        values=[anchor(rid,"train") if task=="A" else episodes(rid,"fit","SET" if task=="SET" else "known",delay,1024)
                for rid in ids]
        data[delay]=tuple(torch.stack(col) for col in zip(*values))
    return data


def train(models,ids,member_ids,task,steps,name,device):
    path=OUT/"fits"/name
    final=path/"model.json"
    if final.exists():
        return load_checkpoint(final,device=torch.device("cpu"))["members"]
    ens=Ensemble(models,device)
    trainable=[p for p in ens.p.values() if p.requires_grad]
    opt=torch.optim.AdamW(trainable,lr=.0015 if task=="A" else .003,weight_decay=.00008,foreach=False)
    data={d:tuple(v.to(device) for v in vs) for d,vs in inputs(ids,task).items()}
    g=[torch.Generator().manual_seed(seed("stream",rid,task)) for rid in ids]
    ids_per_step=[]
    for i,gen in enumerate(g):
        if task=="A":
            ids_per_step.append(torch.randint(data[0][0].shape[1],(steps,64),generator=gen))
        else:
            idx=torch.randint(1024,(steps,32),generator=gen)*2
            ids_per_step.append(torch.stack((idx,idx+1),-1).flatten(1))
    batches=torch.stack(ids_per_step).to(device)
    idx_members=torch.tensor(member_ids,device=device)
    which=torch.arange(len(ids),device=device)[:,None]
    started=time.perf_counter()
    ck=path/"progress.json"
    first=0
    elapsed=0.
    if ck.exists():
        old=load_checkpoint(ck,device=torch.device(device))
        first=old["step"]
        elapsed=old["seconds"]
        with torch.no_grad():
            for k,p in ens.p.items():
                p.copy_(old["weights"][k])
        opt.load_state_dict(old["optimizer"])
    for step in range(first,steps):
        delay=0 if task=="A" else 1+step%2
        x,y=data[delay]
        ids_here=batches[:,step]
        x=x[which,ids_here][idx_members]
        y=y[which,ids_here][idx_members]
        opt.zero_grad(set_to_none=True)
        logits,_,_=ens.run(x)
        loss=F.cross_entropy(logits.flatten(0,1),y.flatten(),reduction="none").reshape(len(models),-1).mean(1)
        loss.sum().backward()
        # Per-organism norm preserves independent optimizer dynamics for all arms.
        squares=torch.stack([p.grad.flatten(1).square().sum(1) if p.ndim>1 else p.grad.square()
                             for p in trainable if p.grad is not None]).sum(0)
        if not torch.isfinite(squares).all() or not torch.isfinite(loss).all():
            raise FloatingPointError(f"{name} at update {step}")
        clip=(3/(squares.sqrt()+1e-6)).clamp(max=1)
        for p in trainable:
            if p.grad is not None:
                p.grad.mul_(clip.view(-1,*([1]*(p.ndim-1))))
        opt.step()
        if (step+1)%128==0:
            save_checkpoint(ck,dict(weights={k:v.detach() for k,v in ens.p.items()},
                                    optimizer=opt.state_dict(),step=step+1,seconds=elapsed+time.perf_counter()-started))
    states=ens.states()
    save_checkpoint(final,dict(members=states,steps=steps,ids=ids,member_ids=member_ids))
    save_json(path/"cost.json",dict(steps=steps,members=len(models),seconds=elapsed+time.perf_counter()-started,
              updates=steps*len(models),presentations=steps*len(models)*64))
    return states


def assign(models,states):
    for m,state in zip(models,states,strict=True):
        m.load_state_dict(state)
    return models


@torch.no_grad()
def evaluate(ensemble,panels,member_ids,mode="native",chunk=128):
    ids=torch.tensor(member_ids,device=panels.device)
    outputs=[ensemble.run(x[ids],mode) for x in panels.split(chunk,dim=1)]
    return tuple(torch.cat(column,dim=1) for column in zip(*outputs))
