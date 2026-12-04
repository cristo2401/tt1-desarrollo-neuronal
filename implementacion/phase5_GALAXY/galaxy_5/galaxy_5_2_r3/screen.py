"""Equal-budget closed-form readout assays of typed programs in the parent body."""
import time
import torch
from torch.nn import functional as F
from neurodev_galaxy2.runtime_fast import BatchedCheckInterpreter
from galaxy4r1.programs import verified
from design import ART,panel,path_for,put,load_json
from phenotype import get_parent

@torch.inference_mode()
def encode(parent, bank, p, device):
    x=p.x.to(device)
    readings=[]; probes=[]
    for triple in bank['triples']:
        for arm in triple['arms']:
            block=BatchedCheckInterpreter(verified(arm['row']),initialization_seed=triple['init']).to(device)
            state={}
            for step,xt in enumerate(x.unbind(1)):
                r=block(xt,state);state=r.next_state
                if step==0:
                    write=sum((s[::2]-s[1::2]).square().mean() for s in state.values())
            value=x[:,-1]+.5*(r.output-x[:,-1])
            pooled=(value+parent.body(value)).mean(1)
            h=parent.heads['A'][0](pooled)
            readings.append(h)
            # Twin perturbation response uses paired inputs and no target labels.
            probes.append(torch.stack([torch.as_tensor(write,device=device).sqrt(),
                (r.output[::2]-r.output[1::2]).square().mean().sqrt(),
                (h[::2]-h[1::2]).square().mean().sqrt(),
                h.square().mean().sqrt()]))
    return torch.stack(readings),torch.stack(probes)

@torch.inference_mode()
def assay(q,bank,parent,device,*,role='inner',size=None):
    parent=parent.to(device)
    def matrices(split,delays):
        x=[];y=[];probes=[]
        for d in delays:
            p=panel(q,'B',split,d,pairs=size)
            features,response=encode(parent,bank,p,device)
            x.append(features);y.append((2*p.y[:,-1]-1).to(device))
            probes.append(response)
        return x,y,torch.cat(probes,-1)
    # All heads see the same stimuli. The solve uses double precision for stability.
    tr,y,probes=matrices('train',(1,2));z=torch.cat(tr,1).double()
    def intercept(v):
        return F.pad(v,(0,1),value=1)
    z=intercept(z)
    eye=torch.eye(z.shape[-1],device=device,dtype=z.dtype)
    weights=torch.linalg.solve(z.mT@z+.1*eye,z.mT@torch.cat(y).double())
    delays=(1,2,4) if role=='outer' else (1,2)
    xx,yy,_=matrices(role,delays)
    scores=[]
    for x,target in zip(xx,yy):
        prediction=(intercept(x.double())@weights.unsqueeze(-1)).squeeze(-1)
        scores.append(((prediction>0)==(target>0)).sum(1))
    return dict(correct=torch.stack(scores,1).tolist(),n=[len(y) for y in yy],
                responses=torch.log1p(probes).cpu().tolist())

def screen_job(q,role,device):
    outer=role=='outer'
    if outer:assert (ART/'decision_seal.json').exists()
    target=path_for('external_screen' if outer else 'screen',q)
    if target.exists():return load_json(target)
    bank=load_json(path_for('banks',q));parent=get_parent(q)
    started=time.perf_counter()
    # Limit memory to one trío per call while retaining batched readout solves.
    result=assay(q,bank,parent,device,role=role)
    if device=='cuda':torch.cuda.synchronize()
    return put(target,dict(**result,seconds=time.perf_counter()-started,device=device,query=q))
