import copy
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from red import HERE, MACROS, Diccionario600k, program
from modelos import Images, BATCH, init, recipe, write, sha

OUT=HERE/'resultados'
SEEDS=list(range(601031,601036))
FAMILIES=('parches','hibrida')


def read(p):
    return json.loads(p.read_text())


def save(path,obj):
    tmp=path.with_suffix('.partial')
    torch.save(obj,tmp)
    tmp.replace(path)


@torch.inference_mode()
def predictions(net,x):
    net.eval()
    one,both=[],[]
    for images in x.split(256):
        images=images.contiguous(memory_format=torch.channels_last)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            native=net(images).float()
            mirror=net(images.flip(-1)).float()
        if not torch.isfinite(native+mirror).all(): raise FloatingPointError('predicción no finita')
        one.append(native.argmax(1))
        both.append((native+mirror).argmax(1))
    return torch.cat(one),torch.cat(both)


def epoch(net,opt,data,pool,seed,ep,epochs,rate):
    net.train()
    ids,coords,flips=recipe(seed,ep,len(pool))
    rng=np.random.default_rng(seed*7919+ep)
    n=len(ids)
    mix=np.where(rng.random(n)<.4,rng.beta(.25,.25,n),1.)
    mix=np.maximum(mix,1-mix)
    holes=rng.integers(0,25,(n,2))
    erase=rng.random(n)<.4
    warm=min(4,epochs//4)
    losses=[]
    for j in range(n):
        t=ep+(j+1)/n
        factor=t/warm if t<warm else .01+.99*(1+math.cos(math.pi*(t-warm)/(epochs-warm)))/2
        for group in opt.param_groups:
            group['lr']=rate*factor
        x,y=data.batch(pool[ids[j]],(*coords[j],flips[j]))
        if erase[j]:
            a,b=holes[j]
            x[:,:,a:a+8,b:b+8]=0
        lam=float(mix[j])
        if lam<1:
            x=x.mul(lam).add_(x.flip(0),alpha=1-lam)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits=net(x.contiguous(memory_format=torch.channels_last))
            loss=F.cross_entropy(logits,y,label_smoothing=.05)
            if lam<1:
                loss=lam*loss+(1-lam)*F.cross_entropy(logits,y.flip(0),label_smoothing=.05)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),5.,foreach=True)
        opt.step()
        losses.append(loss.detach())
    value=torch.stack(losses).mean().item()
    if not np.isfinite(value): raise FloatingPointError('ajuste no finito')
    return value


def update_average(weights,mean,n):
    if mean is None:
        return {k:v.detach().clone() for k,v in weights.items()}
    for k,v in weights.items():
        if torch.is_floating_point(v):
            mean[k].lerp_(v.detach(),1/n)
        else:
            mean[k].copy_(v)
    return mean


def fit(data,stage,family,variant,rate,seed,epochs):
    name=f'{family}_{variant}_{rate}_{seed}'
    folder=OUT/stage/name
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/'resultado.json'
    if path.exists():
        result=read(path)
        if stage=='final':
            assert result['weights_sha256']==sha(folder/'modelo.pt')
        return result
    net=Diccionario600k(family,variant,seed).cuda()
    groups=[{'params':[p for p in net.parameters() if p.ndim>1],'weight_decay':.03},
            {'params':[p for p in net.parameters() if p.ndim<=1],'weight_decay':0.}]
    opt=torch.optim.AdamW(groups,lr=rate,fused=True)
    mean=None
    history=[]
    resume=folder/'reanudar.pt'
    if resume.exists():
        old=torch.load(resume,weights_only=True)
        net.load_state_dict(old['net'])
        opt.load_state_dict(old['opt'])
        history,mean=old['history'],old['mean']
        del old
    pool=data.final if stage=='final' else data.fit
    start_avg=epochs-max(2,round(epochs*.12))
    for ep in range(len(history),epochs):
        begin=time.monotonic()
        loss=epoch(net,opt,data,pool,seed,ep,epochs,rate)
        if ep>=start_avg:
            mean=update_average(net.state_dict(),mean,1+ep-start_avg)
        torch.cuda.synchronize()
        history.append({'epoch':ep+1,'loss':loss,'seconds':time.monotonic()-begin})
        save(resume,dict(net=net.state_dict(),opt=opt.state_dict(),history=history,mean=mean))
        if stage=='final' and (ep+1)%20==0:
            print(stage,name,ep+1,'épocas',round(loss,3),flush=True)
    net.load_state_dict(mean)
    single,double=predictions(net,data.x[data.select])
    labels=data.y[data.select]
    result=dict(stage=stage,family=family,variant=variant,rate=rate,seed=seed,epochs=epochs,
                single_correct=int((single==labels).sum()),correct=int((double==labels).sum()),n=len(labels),
                parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),
                steps=epochs*(len(pool)//BATCH),seconds=sum(r['seconds'] for r in history),history=history)
    if stage=='final':
        weights=folder/'modelo.pt'
        save(weights,dict(architecture=family,variant=variant,seed=seed,
                          weights={k:v.detach().cpu() for k,v in net.state_dict().items()},
                          mu=(data.mu.cpu().reshape(3)),sigma=(data.sigma.cpu().reshape(3)),
                          library_program=program(variant) if variant!='identidad' else None))
        result.update(weights_sha256=sha(weights),weights=str(weights.relative_to(HERE)))
    write(path,result)
    resume.unlink(missing_ok=True)
    print(stage,name,round(100*result['correct']/result['n'],2),'% validación',round(result['seconds'],1),'s',flush=True)
    return result


def brief(row):
    return {k:v for k,v in row.items() if k!='history'}


def main():
    init()
    data=Images()
    write(OUT/'particiones.json',data.split_hash)
    write(OUT/'programas.json',{v:program(v) for v in MACROS})
    best={}
    control={}
    for family in FAMILIES:
        trials=[fit(data,'cribado',family,v,.002,601011,12) for v in MACROS]
        first=max(trials,key=lambda r:r['correct'])['variant']
        for v in (first,'identidad'):
            values=[fit(data,'seleccion',family,v,rate,601021,30) for rate in (.001,.0025)]
            (control if v=='identidad' else best)[family]=brief(max(values,key=lambda r:r['correct']))
    win=max(best,key=lambda f:best[f]['correct'])
    other=next(f for f in FAMILIES if f!=win)
    selection=dict(winner=best[win],identity=control[win],alternative=best[other],controls=control)
    write(OUT/'seleccion.json',selection)
    for i,seed in enumerate(SEEDS):
        for role in ('winner','identity','alternative'):
            if role=='alternative' and i>=3:continue
            r=selection[role]
            fit(data,'final',r['family'],r['variant'],r['rate'],seed,100)


if __name__=='__main__':
    main()
