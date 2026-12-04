import os,time
from pathlib import Path
import torch
from torch.nn import functional as F
from galaxy50.runtime import fingerprint
from galaxy52.training import measure,forward_episode
from neurodev_galaxy2.durability import load_checkpoint,save_checkpoint
from .common import ART,settings,capture_rng,restore_rng,resource_guard

def guard():
    ART.mkdir(parents=True,exist_ok=True);resource_guard(ART)
    if (ART/'STOP').exists() or time.time()>float(os.getenv('GALAXY52R2_DEADLINE','inf')):
        raise RuntimeError('paused at durable boundary; resume unchanged')

def evaluate(m,task,inners,interventions=False):
    return {str(k):measure(m,task,p,interventions=interventions) for k,p in inners.items()}

def utility(metrics):
    return sum(v['intact']['final_accuracy'] for v in metrics.values())/len(metrics)

def fit(m,task,p,inners,*,updates,stream,directory,alternate=None,device='cpu',pause=None):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    m.to(device);m.active_task=task;cfg=settings()
    x,y=p.tensors(device); alt=alternate.tensors(device) if alternate else None
    if alt is not None and len(alt[0])!=len(x):raise ValueError('alternate length')
    schedule=torch.randint(len(x),(updates,cfg['batch_size']),generator=torch.Generator().manual_seed(stream))
    pars=[v for v in m.parameters() if v.requires_grad]
    opt=torch.optim.AdamW(pars,lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'],foreach=False)
    identity=dict(initial=fingerprint(m),task=task,panel=p.sha256,
                  inner={str(k):v.sha256 for k,v in inners.items()},updates=updates,stream=stream,
                  alternate=alternate.sha256 if alternate else None,device=str(device),settings=cfg)
    path=directory/'checkpoint.json';start=0;elapsed=0.;curves=[];presentations=0
    if path.exists():
        ck=load_checkpoint(path,device=torch.device(device))
        if ck['identity']!=identity:raise ValueError('resume identity changed')
        m.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);restore_rng(ck['rng'])
        start,elapsed,curves,presentations=(ck[k] for k in ('update','seconds','curves','presentations'))
    else:curves.append(dict(update=0,metrics=evaluate(m,task,inners)))
    began=time.perf_counter()
    for step in range(start+1,updates+1):
        m.train();opt.zero_grad(set_to_none=True)
        xx,yy=alt if alt is not None and step%2==0 else (x,y)
        ids=schedule[step-1].to(device);target=yy[ids];mask=target>=0
        zz=forward_episode(m,xx[ids]);loss=F.cross_entropy(zz[mask],target[mask])
        if not torch.isfinite(loss):raise FloatingPointError('loss')
        loss.backward()
        try:torch.nn.utils.clip_grad_norm_(pars,cfg['gradient_clip'],foreach=False,error_if_nonfinite=True)
        except RuntimeError as e:
            if 'non-finite' not in str(e):raise
            raise FloatingPointError('gradient') from e
        opt.step();presentations+=len(ids)*xx.shape[1]
        if not all(torch.isfinite(v).all() for v in pars):raise FloatingPointError('weights')
        if step in (128,512,1024) or step==updates:
            curves.append(dict(update=step,metrics=evaluate(m,task,inners)))
        if step%cfg['checkpoint_interval']==0 or step==updates or step==pause:
            ck=dict(identity=identity,description=m.description(),model=m.state_dict(),optimizer=opt.state_dict(),
                    rng=capture_rng(),update=step,seconds=elapsed+time.perf_counter()-began,curves=curves,
                    presentations=presentations,state={},episode_boundary=True)
            save_checkpoint(path,ck);guard()
        if step==pause:return dict(status='PAUSED',update=step)
    return dict(status='COMPLETE',updates=updates,checkpoint=str(path),curves=curves,
                seconds=elapsed if start==updates else ck['seconds'],presentations=presentations,
                fingerprint=fingerprint(m))
