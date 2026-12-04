import time
import torch
from torch.nn import functional as F

from channels import episodes as single
from neurodev_galaxy2.durability import load_checkpoint, save_checkpoint
from scenes import OUT, pad_old, scenes, seed
from training import Ensemble,assign


STEPS=1536


def panel(ids,replay,delay,device):
    rows=[]
    for rid in ids:
        if replay:
            x,y,_=single(rid,"r7_replay_train","known",delay,1024)
            x=pad_old(x)
            size=2
        else:
            x,y,*_=scenes(rid,"fit","known",delay,1024)
            size=8
        rows.append((x.unflatten(0,(1024,size)),y.unflatten(0,(1024,size))))
    return tuple(torch.stack(v).to(device) for v in zip(*rows))


def train_group(models,ids,name,groups,per_group,arm,panels,device):
    path=OUT/"fits"/f"batch_{name}_{groups[0]}_{arm}"
    ens=Ensemble(models,device)
    active=[p for p in ens.p.values() if p.requires_grad]
    opt=torch.optim.AdamW(active,lr=.002,weight_decay=.00008,foreach=False)
    batches=torch.stack([torch.randint(1024,(STEPS,32),generator=torch.Generator().manual_seed(seed(rid,"batch"))) for rid in ids]).to(device)
    members=torch.arange(len(ids),device=device)[:,None]
    progress=path/"progress.json"
    start=0
    seconds=0.
    if progress.exists():
        ck=load_checkpoint(progress,device=torch.device(device))
        assert ck["ids"]==ids and ck["arm"]==arm
        with torch.no_grad():
            for k,v in ens.p.items():
                v.copy_(ck["weights"][k])
        opt.load_state_dict(ck["optimizer"])
        start,seconds=ck["step"],ck["seconds"]
    t0=time.perf_counter()
    for step in range(start,STEPS):
        replay=step%4==3
        delay=1+((step//4)%2 if replay else (step-step//4)%2)
        x,y=panels[replay,delay]
        index=batches[:,step,:32 if replay else 8]
        xx=x[members,index].flatten(1,2)
        yy=y[members,index].flatten(1,2)
        opt.zero_grad(set_to_none=True)
        z,_,_=ens.run(xx)
        loss=F.cross_entropy(z.flatten(0,1),yy.flatten(),reduction="none").reshape(len(ids),-1).mean(1)
        loss.sum().backward()
        grads=[p.grad for p in active if p.grad is not None]
        norm=torch.stack([v.reshape(len(ids),-1).square().sum(1) for v in grads]).sum(0).sqrt()
        if not torch.isfinite(loss).all() or not torch.isfinite(norm).all():
            raise FloatingPointError((name,groups,arm,step))
        clip=(3/(norm+1e-6)).clamp(max=1)
        for grad in grads:
            grad.mul_(clip.reshape(-1,*([1]*(grad.ndim-1))))
        opt.step()
        if (step+1)%128==0:
            save_checkpoint(progress,dict(ids=ids,arm=arm,weights={k:v.detach() for k,v in ens.p.items()},
                   optimizer=opt.state_dict(),step=step+1,seconds=seconds+time.perf_counter()-t0))
    states=ens.states()
    elapsed=seconds+time.perf_counter()-t0
    for i,g in enumerate(groups):
        section=slice(i*per_group,(i+1)*per_group)
        final=OUT/"fits"/f"{name}_{g}_{arm}"/"model.json"
        save_checkpoint(final,dict(ids=ids[section],arm=arm,states=states[section],steps=STEPS,batch_seconds=elapsed))


def restore(models,ids,name,g,arm):
    v=load_checkpoint(OUT/"fits"/f"{name}_{g}_{arm}"/"model.json",device=torch.device("cpu"))
    assert v["ids"]==ids and v["arm"]==arm and v["steps"]==STEPS
    return assign(models,v["states"])
