import torch
from red_pura import HERE,PLANS,SoloDiccionario,physical,build
from ajustar import epoch,predictions,update_average,save,read
from modelos import Images,init,write,sha,BATCH
from verificar import audit
import time

OUT=HERE/'resultados'
SEEDS=list(range(601031,601036))


def fit(data,variant,seed,rate,epochs,stage,architecture="local"):
    target=OUT if architecture=='local' else OUT/architecture
    folder=target/stage/f'{variant}_{seed}_{rate}'
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/'resultado.json'
    if path.exists():
        record=read(path)
        if stage=='final':assert sha(HERE/record['weights'])==record['sha256']
        return record
    net=build(architecture,variant,seed).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=rate,weight_decay=.03,fused=True)
    temp=folder/'reanudar.pt'
    mean=None
    history=[]
    if temp.exists():
        saved=torch.load(temp,weights_only=True)
        net.load_state_dict(saved['model'])
        opt.load_state_dict(saved['opt'])
        history,mean=saved['history'],saved['mean']
    pool=data.final if stage=='final' else data.fit
    start_avg=epochs-max(2,round(epochs*.12))
    for ep in range(len(history),epochs):
        start=time.monotonic()
        loss=epoch(net,opt,data,pool,seed,ep,epochs,rate)
        if ep>=start_avg:mean=update_average(net.state_dict(),mean,ep-start_avg+1)
        torch.cuda.synchronize()
        history.append({'epoch':ep+1,'loss':loss,'seconds':time.monotonic()-start})
        save(temp,dict(model=net.state_dict(),opt=opt.state_dict(),history=history,mean=mean))
        if stage=='final' and (ep+1)%25==0:print(stage,variant,seed,ep+1,flush=True)
    net.load_state_dict(mean)
    one,tta=predictions(net,data.x[data.select])
    lab=data.y[data.select]
    record=dict(variant=variant,seed=seed,lr=rate,epochs=epochs,steps=epochs*(len(pool)//BATCH),
                correct=int((tta==lab).sum()),simple=int((one==lab).sum()),n=len(lab),history=history)
    if stage=='final':
        dest=folder/'modelo.pt'
        save(dest,dict(variant=variant,architecture=architecture,seed=seed,state={k:v.cpu() for k,v in net.state_dict().items()},
                       program=physical(variant),mu=data.mu.flatten().cpu(),sigma=data.sigma.flatten().cpu()))
        record.update(weights=str(dest.relative_to(HERE)),sha256=sha(dest))
    write(path,record)
    temp.unlink(missing_ok=True)
    print(stage,variant,seed,rate,record['correct']/50,'validación',round(sum(r['seconds'] for r in history),1),'s',flush=True)
    return record


def main():
    init()
    write(OUT/'equivalencia.json',audit())
    data=Images()
    write(OUT/'split.json',data.split_hash)
    write(OUT/'programas.json',{v:physical(v) for v in PLANS})
    candidates=[fit(data,v,601011,lr,12,'seleccion') for v in PLANS for lr in (.001,.0025)]
    winners={}
    for ctl in (False,True):
        r=max((r for r in candidates if (r['variant']=='control_lineal')==ctl),key=lambda r:r['correct'])
        winners['control' if ctl else 'principal']={k:v for k,v in r.items() if k!='history'}
    write(OUT/'seleccion.json',winners)
    for i,seed in enumerate(SEEDS):
        for role,r in winners.items():
            if role=='control' and i>=3:continue
            fit(data,r['variant'],seed,r['lr'],100,'final')


if __name__=='__main__':
    main()
