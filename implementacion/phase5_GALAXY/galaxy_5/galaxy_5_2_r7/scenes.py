from pathlib import Path
import random

import torch

from channels import SPARSE
from neurodev_galaxy2.durability import derived_seed

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"artifacts"
ARMS=("blind","late","fixed","learned")
DOMAINS=("known","geometry","channel","joint")


def seed(*parts):
    return derived_seed("GALAXY_R7_INSTRUCTION_V1",*parts)


def split_patterns():
    orbits={}
    for row in SPARSE:
        tail=row[1:]
        rotations=[tuple(tail[i:]+tail[:i]) for i in range(7)]
        orbits.setdefault(min(rotations),[]).append(row)
    keys=sorted(orbits)
    random.Random(seed("split")).shuffle(keys)
    return tuple(torch.tensor([row for k in ks for row in orbits[k]],dtype=torch.float32)
                 for ks in (keys[:20],keys[20:]))


KNOWN,NOVEL=split_patterns()


def scenes(rid,role,domain,delay,n,*,noise=.30,hard=False):
    """Return complete eight-example counterfactual blocks. No label enters the read call."""
    if domain not in DOMAINS:
        raise ValueError(domain)
    rng=torch.Generator().manual_seed(seed(rid,role,domain,delay,noise,hard))
    bank=NOVEL if domain in ("geometry","joint") else KNOWN
    ai=torch.randint(len(bank),(n,),generator=rng)
    if hard:
        similarity=(bank[ai]@bank.T).abs()
        similarity[torch.arange(n),ai]=-1
        bi=torch.multinomial((similarity==similarity.max(1,keepdim=True).values).float(),1,generator=rng).flatten()
    else:
        bi=(ai+torch.randint(1,len(bank),(n,),generator=rng))%len(bank)
    templates=torch.stack((bank[ai],bank[bi]),1)
    pool=torch.arange(40,47) if domain in ("channel","joint") else torch.arange(32)
    first=torch.randint(len(pool),(n,),generator=rng)
    second=(first+torch.randint(1,len(pool),(n,),generator=rng))%len(pool)
    ch=pool[torch.stack((first,second),1)]
    raw=noise*torch.randn(n,delay+1,8,48,generator=rng)
    raw[:,:,:,47]=0
    raw[:,0,:,47]=1
    raw[:,-1,:,47]=-1
    take=raw[:,0].transpose(1,2)[torch.arange(n)[:,None],ch]
    perpendicular=take-(take*templates).sum(-1,keepdim=True)*templates/6
    norms=perpendicular.norm(dim=-1,keepdim=True)
    common=norms.square().mean(1,keepdim=True).sqrt()
    raw[:,0].transpose(1,2)[torch.arange(n)[:,None],ch]=perpendicular*common/norms.clamp_min(1e-8)
    # Enumerate the full factorial in a fixed order, with identical noise within each scene.
    j=torch.arange(8)
    bits=torch.stack((j//4,(j//2)%2),1)
    choice=j%2
    labels=bits[j,choice].repeat(n)
    other=bits[j,1-choice].repeat(n)
    x=torch.zeros(n,8,delay+1,8,49)
    x[...,:48]=raw[:,None]
    for side in (0,1):
        source=x[:,:,0,:,:47].transpose(-1,-2)
        source[torch.arange(n)[:,None],j[None,:],ch[:,side,None]] += 1.5*(2*bits[:,side,None]-1)*templates[:,side,None,:]
    x[:,:,0,:,48]=templates[:,choice,:]
    return x.flatten(0,1),labels,other,ch[:,choice].flatten(),ch[:,1-choice].flatten()


def pad_old(x):
    return torch.nn.functional.pad(x,(0,1))


def oracle(x):
    cue=x[:,0,:,48]
    projection=(x[:,0,:,:47]*cue[:,:,None]).sum(1)
    picked=projection.abs().argmax(1)
    return projection.gather(1,picked[:,None]).flatten()>0


def measures(pred,labels):
    p=pred.reshape(-1,2,2,2).bool()
    y=labels.reshape_as(p).bool()
    ok=p==y
    conflict=torch.tensor([[False,True],[True,False]],device=p.device)
    disagree=ok[:,conflict,:]
    target_flips=torch.cat(((p[:,0,:,0]!=p[:,1,:,0]).flatten(),(p[:,:,0,1]!=p[:,:,1,1]).flatten()))
    other_stable=torch.cat(((p[:,:,0,0]==p[:,:,1,0]).flatten(),(p[:,0,:,1]==p[:,1,:,1]).flatten()))
    return dict(n=ok.numel(),correct=int(ok.sum()),conflicting_pairs=disagree.shape[0]*2,
        both_correct=int(disagree.all(-1).sum()),both_wrong=int((~disagree).all(-1).sum()),
        changed_on_conflict=int((p[...,0][:,conflict]!=p[...,1][:,conflict]).sum()),
        conflict_correct=int(disagree.sum()),agree_correct=int(ok[:,~conflict,:].sum()),
        interventions=target_flips.numel(),target_flip=int(target_flips.sum()),other_stable=int(other_stable.sum()),
        cue_a=int(ok[:,:,:,0].sum()),cue_b=int(ok[:,:,:,1].sum()))
