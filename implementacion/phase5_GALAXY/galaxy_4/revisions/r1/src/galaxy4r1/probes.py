"""Outcome-blind descriptor and read-only state/learning instrumentation."""
import copy
import math

import torch
from torch.nn import functional as F
from neurodev_galaxy2.runtime_fast import BatchedCheckInterpreter
from neurodev_galaxy2.twins import module_sha256
from galaxy35.common import capture_rng,restore_rng
from .programs import verified


@torch.inference_mode()
def descriptor(row,initialization=440023,scale=1.,learned_module=None):
    m=BatchedCheckInterpreter(verified(row),initialization_seed=initialization) if learned_module is None else copy.deepcopy(learned_module).cpu()
    rng=torch.Generator().manual_seed(440024)
    x=torch.randn(8,8,48,generator=rng)*scale;y=x.clone();y[:,0]+=.1*scale
    a,b=m(x,{}),m(y,{})
    d=(a.output-b.output).square().mean((0,2)).sqrt()
    span=float(d[1:].sum()/d.sum().clamp_min(1e-12))
    e=float((m(y,a.next_state).output-b.output).square().mean().sqrt())
    if not math.isfinite(span+e):raise FloatingPointError('descriptor nonfinite')
    return {'spatial_span':min(1.,max(0.,span)),'state_effect':e/(1+e),
            'cell':[min(7,int(8*span)),min(7,int(8*e/(1+e)))]}


@torch.inference_mode()
def memory_probe(model,panel,*,slot='Q'):
    if not panel.mechanism.episodic:return {'applicable':False,'reason':'single_call_task'}
    before=module_sha256(model);rng=capture_rng();clone=copy.deepcopy(model);clone.eval()
    device=next(clone.parameters()).device;x,y,_=panel.device_tensors(device)
    x=x.reshape(-1,2,8,48);y=y.reshape(-1,2)
    a,state,_=clone(x[:,0],{});natural,_,_=clone(x[:,1],state)
    def metric(z,target):
        return {'accuracy':float((z.argmax(-1)==target).float().mean()),'loss':float(F.cross_entropy(z,target))}
    def transform(order=None):
        result={c:{} for c in state}
        for c,items in state.items():
            for k,v in items.items():
                if slot is None or k.startswith(slot+'/'):
                    if order is not None:result[c][k]=v[order]
                else:result[c][k]=v
        return result
    reset,_,_=clone(x[:,1],transform())
    permutations=[]
    # Eight deterministic cyclic derangements; identical transform for all state tensors.
    shifts=[max(1,(i+1)*len(x)//9) for i in range(8)]
    for shift in shifts:
        order=torch.arange(len(x),device=device).roll(shift)
        assert not bool((order==torch.arange(len(x),device=device)).any())
        z,_,_=clone(x[:,1],transform(order));permutations.append(metric(z,y[:,1]))
    has_state=any((slot is None or k.startswith(slot+'/')) for items in state.values() for k in items)
    if not has_state:assert torch.equal(natural,reset)
    result={'applicable':True,'slot':slot,'first':metric(a,y[:,0]),'second_natural':metric(natural,y[:,1]),
            'second_reset':metric(reset,y[:,1]),'second_permuted':permutations,'shifts':shifts,
            'combined':metric(torch.stack((a,natural),1).flatten(0,1),y.flatten()),
            'natural_reset_rms':float((natural-reset).square().mean().sqrt()),
            'state_present':has_state,'state_bytes':sum(v.numel()*v.element_size() for items in state.values() for v in items.values()),
            'updates':0,'episodes':len(x)}
    restore_rng(rng)
    if module_sha256(model)!=before:raise AssertionError('state probe changed weights')
    return result


def learning_probe(model,panel):
    before=module_sha256(model);rng=capture_rng();clone=copy.deepcopy(model)
    device=next(clone.parameters()).device;x,y,_=panel.device_tensors(device);x=x[:32];y=y[:32]
    clone.zero_grad(set_to_none=True)
    if panel.mechanism.episodic:
        e=x.reshape(-1,2,8,48);a,s,_=clone(e[:,0],{});b,_,_=clone(e[:,1],s)
        z=torch.stack((a,b),1).flatten(0,1)
    else:z,_,_=clone(x,{})
    F.cross_entropy(z,y).backward()
    groups={}
    for name,p in clone.named_parameters():
        group='Q' if name.startswith('slots.Q') else 'P' if name.startswith('slots.P') else 'gate' if name.startswith('gates') else 'host'
        d=groups.setdefault(group,{'weight_squared':0.,'gradient_squared':0.,'parameters':0,'missing_gradient_parameters':0})
        d['weight_squared']+=float(p.detach().square().sum());d['parameters']+=p.numel()
        if p.grad is None:d['missing_gradient_parameters']+=p.numel()
        else:d['gradient_squared']+=float(p.grad.detach().square().sum())
    for d in groups.values():
        d['weight_rms']=(d['weight_squared']/max(1,d['parameters']))**.5
        d['gradient_l2']=d['gradient_squared']**.5
    result={'groups':groups,'gates':{k:float(v.detach().tanh()) for k,v in clone.gates.items()},
            'readout_rms':float(z.detach().square().mean().sqrt()),
            'confident_readout_fraction':float((z.detach().softmax(-1).max(-1).values>.99).float().mean()),
            'saturation_scope':'readout confidence and tanh gates, not all hidden neurons','updates':0}
    restore_rng(rng)
    if module_sha256(model)!=before:raise AssertionError('gradient probe changed weights')
    return result
