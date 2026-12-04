"""Three visible glyphs, four equally likely arrows, and frozen tournaments on fresh maps."""
from functools import lru_cache
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from learner71 import COMPASS,distribution
from games_r1 import randoms
from design_r3 import TASKS,PAIRS,case,seed

@lru_cache(maxsize=2048)
def context(panel,league):
    c=case(panel,league)
    sig=np.eye(4)[[int(c["flip"]),int(not c["flip"]),2]].copy()
    # C remains visibly distinct. Its nearest old glyph is counterbalanced independently of the payoff.
    sig[2]=.75*sig[2]+.25*sig[TASKS.index(c["near"])]
    x=np.zeros((3,4,8))
    x[:,:,0]=1.
    x[:,:,2:6]=np.eye(4)[None]
    x[:,:,6]=(sig[:,0]-sig[:,1])[:,None]
    x[:,:,7]=sig[:,2,None]
    truth=(np.arange(4)[None]+np.array([0,2,c["turn"]])[:,None])%4
    return sig,x,truth

@dataclass
class Profile:
    p:np.ndarray
    z:np.ndarray
    tags:np.ndarray
    sources:np.ndarray
    accuracy:np.ndarray
    tied:np.ndarray

def profile(m,ctx):
    sig,x,truth=ctx
    w,proto,_,tags=m.views()
    distances=np.abs(sig[:,None,:]-proto).sum(-1)
    slot=distances.argmin(1)
    tag=np.asarray(tags)[slot]
    z=np.einsum("tai,tib->tab",x,w[slot])+x[:,:,1,None]
    p=distribution(z,COMPASS)
    score=p[np.arange(3)[:,None],np.arange(4)[None,:],truth].mean(1)*100.
    h=m.body.heads[0]
    return Profile(p,z,tag,np.array([h.routes[int(t)] for t in tag]),score,
                   (distances==distances.min(1,keepdims=True)).sum(1)>1)

def prof_hash(v):
    # Full behavioral phenotype at each possible input, including its resident source.
    h=sha256()
    for arr in (v.p,v.tags,v.sources):
        h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()

@lru_cache(maxsize=2048)
def arrows(world):
    return np.random.default_rng(world).integers(4,size=40,dtype=np.int8)

@lru_cache(maxsize=4096)
def practice_input(panel,league,member,block,e):
    seat=e%2
    world=seed(panel,league,"practica",block,e//2)
    a=(arrows(world)+2*seat)%4
    ks=np.array([seed(panel,league,member,"movimiento",block,e,who) for who in ("actor","rival")],dtype=np.uint64)
    u=randoms(ks)
    return a,u[0],u[1]

def sample(p,u):
    return (u[...,None]>=p.cumsum(-1)[...,:-1]).sum(-1)

def train_matches(panel,ks,current,opponents,block,e,tasks):
    raw=[practice_input(panel,i,j,block,e) for i,_,_,j in ks]
    a,uf,ur=(np.stack(v) for v in zip(*raw,strict=True))
    other=(a+2)%4
    row=np.arange(len(ks))[:,None]
    task=np.asarray(tasks)[:,None]
    p=np.stack([v.p for v in current])[row,task,a]
    z=np.stack([v.z for v in current])[row,task,a]
    q=np.stack([v.p for v in opponents])[row,task,other]
    actions=sample(p,uf)
    opposing=sample(q,ur)
    contexts=[context(panel,k[0]) for k in ks]
    coords=np.stack([c[1] for c in contexts])[row,task,a]
    target=np.stack([c[2] for c in contexts])[row,task,a]
    rewards=(actions==target).astype(np.int8)-(opposing==(target+2)%4).astype(np.int8)
    return [dict(x=coords[k],z=z[k],p=p[k],tag=np.full(40,v.tags[t]),action=actions[k],
                 reward=rewards[k],signature=contexts[k][0][t])
            for k,(v,t) in enumerate(zip(current,tasks,strict=True))]

@lru_cache(maxsize=2048)
def exam_inputs(panel,league,member,block,cut,task):
    maps=[];actor=[];rival=[]
    for pair in range(PAIRS):
        world=seed(panel,league,"examen",block,cut,task,pair)
        for seat in (0,1):
            maps.append((arrows(world)+2*seat)%4)
            actor.append(seed(panel,league,member,"examen_actor",block,cut,task,pair,seat))
            rival.append(seed(panel,league,member,"examen_rival",block,cut,task,pair,seat))
    return np.stack(maps),randoms(np.asarray(actor,dtype=np.uint64)),randoms(np.asarray(rival,dtype=np.uint64))<.55

def exam(panel,key,v,block,cut,t):
    league,_,_,member=key
    a,u,rival=exam_inputs(panel,league,member,block,cut,t)
    action=sample(v.p[t,a],u)
    correct=action==context(panel,league)[2][t,a]
    diff=correct.sum(1)-rival.sum(1)
    return dict(hits=int(correct.sum()),trials=int(correct.size),wins=int((diff>0).sum()),
                ties=int((diff==0).sum()),games=len(diff))

def local(m,source):
    # Bytes in cold storage are visible exclusively to the examiner.
    return np.column_stack([h.weights(source) for h in m.body.heads])

def common(m):
    return np.column_stack([h.common for h in m.body.heads])

def exact_weights(ctx,t,weights):
    _,x,truth=ctx
    p=distribution(x[t]@weights+x[t,:,1,None],COMPASS)
    return float(100*p[np.arange(4),truth[t]].mean())

def anchor(m,v,t,block):
    src=int(v.sources[t])
    return dict(block=block,source=src,tag=int(v.tags[t]),score=float(v.accuracy[t]),
                common=common(m).tolist(),local=local(m,src).tolist())

def read_branch(m,v,ctx,t,ref,seen,lineage):
    src=int(v.sources[t]);old=ref["source"]
    h=m.body.heads[0]
    shared=[TASKS[s] for s in seen if s!=t and v.sources[s]==src]
    if src==old:
        state="compartida" if shared else "exclusiva"
    elif old in h.live:
        state="residente_sin_servir"
    elif old in h.cold:
        state="archivo"
    else:
        state="eliminada"
    cur_common=common(m);cur_local=local(m,src)
    orig_common=np.array(ref["common"]);orig_local=np.array(ref["local"])
    natural=float(v.accuracy[t])
    old_full=exact_weights(ctx,t,orig_common+orig_local)
    new_old=exact_weights(ctx,t,cur_common+orig_local)
    old_new=exact_weights(ctx,t,orig_common+cur_local)
    lineage_id=src
    ancestors=[]
    while str(lineage_id) in lineage:
        lineage_id=lineage[str(lineage_id)]
        if lineage_id is None:
            break
        ancestors.append(lineage_id)
    assert abs(old_full-ref["score"])<1e-10
    return dict(origin=old,source=src,tag=int(v.tags[t]),state=state,shared_with=shared,
                copy_descendant=old in ancestors,original_tag=ref["tag"],tie=bool(v.tied[t]),
                natural=natural,original_available=(exact_weights(ctx,t,cur_common+local(m,old))
                        if old in h.live or old in h.cold else None),
                restored_local=new_old,restored_common=old_new,restored_both=old_full,
                zero_local=exact_weights(ctx,t,cur_common),
                best_live=max(exact_weights(ctx,t,cur_common+local(m,s)) for s in h.live),
                common_effect=.5*((new_old-old_full)+(natural-old_new)),
                local_route_effect=.5*((old_new-old_full)+(natural-new_old)))
