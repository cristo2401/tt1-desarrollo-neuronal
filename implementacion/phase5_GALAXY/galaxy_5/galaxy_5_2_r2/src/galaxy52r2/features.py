"""Label-free functional signatures, including multistep causal responses."""
from functools import lru_cache
import math
import torch
from galaxy46r2.behavior import descriptor
from galaxy4r1.programs import verified
from neurodev_galaxy2.runtime_fast import BatchedCheckInterpreter
from neurodev_galaxy2.twins import module_sha256

NAMES = ['rms','residual','span','sensitivity','order','state_effect','write','gradient','live','trainable']
NAMES += [f'{mode}_delay{delay}_{where}' for mode in ('local','zero_mean')
          for delay in (1,2,4) for where in ('pooled','tokens','state')]
NAMES += ['parameters','macs','state_bytes','nodes']

def bound(v):
    return v/(1+v)

def rms(x):
    return float(x.square().mean().sqrt())

def probe(row):
    b=descriptor(row); v=verified(row)
    gen=torch.Generator().manual_seed(523201)
    x=.5*torch.randn(8,8,48,generator=gen)
    distractors=[.5*torch.randn(8,8,48,generator=gen) for _ in range(4)]
    direction=torch.randn(8,1,48,generator=gen)
    direction=direction/direction.square().mean().sqrt()
    deltas=[]
    local=torch.zeros_like(x); local[:,0:1]=.1*direction; deltas.append(local)
    pattern=torch.randn(1,8,1,generator=gen); pattern-=pattern.mean(1,keepdim=True)
    pattern/=pattern.square().mean().sqrt(); deltas.append(.1*pattern*direction)
    vectors=[]
    for init in (523211,523212,523213):
        model=BatchedCheckInterpreter(v,initialization_seed=init)
        original=module_sha256(model); values=[]
        with torch.no_grad():
            for delta in deltas:
                a=model(x,{}); c=model(x+delta,{})
                sa,sc=a.next_state,c.next_state
                for t in range(1,5):
                    a=model(distractors[t-1],sa); c=model(distractors[t-1],sc)
                    sa,sc=a.next_state,c.next_state
                    if t in (1,2,4):
                        state=math.sqrt(sum(float((sa[k]-sc[k]).square().mean()) for k in sa))
                        values.extend([rms(a.output.mean(1)-c.output.mean(1))/.1,
                                       rms(a.output-c.output)/.1,state/.1])
        if module_sha256(model)!=original: raise AssertionError('probe changed weights')
        if not all(math.isfinite(z) for z in values): raise FloatingPointError('multistep probe')
        vectors.append(values)
    extra=torch.tensor(vectors,dtype=torch.float64).mean(0).tolist()
    cost=v.cost
    vec=b['vector']+[bound(z) for z in extra]+[
        cost.resident_parameters/3072,cost.forward_macs_per_example/1e6,
        cost.persistent_state_bytes_per_example/4096,len(v.physical_program.nodes)/160]
    assert len(vec)==len(NAMES)
    return dict(vector=vec,base=b,raw_multistep=vectors,live=b['live'],labels_used=False,
                feature_names=NAMES,spatial_temporal_response=max(extra[9:])>1e-6)
