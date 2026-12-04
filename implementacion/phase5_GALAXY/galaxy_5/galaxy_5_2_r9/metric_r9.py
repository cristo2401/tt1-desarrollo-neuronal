"""Episodic functional embeddings. Hidden rule identities are confined to meta-training."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from arena_r9 import ART, FIT_IDS, RULES, banks_for, features, make, rng
from neurodev_galaxy2.durability import load_checkpoint, save_checkpoint
from organism import Action, Organism, accuracy

LOSSES=("proto","margin","contrast","joint")
SEEDS=(713,1873,4219)
EPISODES=512
WINDOW=np.arange(8)
SIGNS=np.stack([2*((WINDOW>>i)&1)-1 for i in range(3)],axis=1)
PROBES=np.stack([features(*(scale*SIGNS.T)) for scale in (.85,.95,1.)])


def describe(x,y):
    cells=((x[:,1:4]>0)@np.array([1,2,4])).astype(int)
    counts=np.bincount(cells,minlength=8)
    sums=np.bincount(cells,weights=np.clip(y,-1,1),minlength=8)
    return np.r_[sums/np.maximum(counts,1),np.minimum(counts/2,1)].astype(np.float32)


def branch_views(m,source):
    local=m.weights(source)
    weights=m.common if local is None else m.common+local
    scores=PROBES[:,:,1]+PROBES@weights
    return np.concatenate((np.clip(scores,-1,1),np.full_like(scores,.5)),axis=-1).astype(np.float32)


def make_meta_data():
    path=ART/"meta"/"views.json"
    if path.exists():
        return load_checkpoint(path,device=torch.device("cpu"))
    rules=np.concatenate((RULES["TRAIN"],1-RULES["TRAIN"]))
    queries=[[] for _ in rules]
    branches=[[] for _ in rules]
    excluded=0
    for rid in FIT_IDS:
        banks=banks_for(rid,("metric_queries","metric_fit","metric_check"))
        for j,rule in enumerate(rules):
            gen=rng("views",rid,j)
            for i in range(48):
                x,y=make(banks["metric_queries"],(("G","S","M")[i%3],rule),16,gen,"iid")
                queries[j].append(describe(x,y))
            for rep in range(3):
                m=Organism(1,"dynamic")
                m.apply(Action("grow",0),0,0)
                prior=rules[(j+int(gen.integers(1,len(rules))))%len(rules)]
                for _ in range(4):
                    x,y=make(banks["metric_fit"],("M",prior),24,gen)
                    m.update(0,x[:16],y[:16],x[16:],y[16:],np.zeros(8,dtype=int))
                m.apply(Action("grow",1,0,"park"),1,1)
                check_x,check_y=make(banks["metric_check"],("M",rule),128,gen)
                for step in range(1,13):
                    x,y=make(banks["metric_fit"],(("G","S","M")[rep],rule),16,gen)
                    rx,ry=make(banks["metric_fit"],("M",prior),8,gen)
                    m.update(1,x,y,rx,ry,np.zeros(8,dtype=int))
                    if step in (4,8,12):
                        if accuracy(m.predict(1,check_x),check_y)>=.875:
                            branches[j].append(branch_views(m,1))
                        else:
                            excluded+=1
    # Keep all admitted examples, with class-specific counts for uniform sampling.
    counts=np.array(list(map(len,branches)))
    assert counts.min()>0
    padded=np.zeros((len(rules),counts.max(),3,16),dtype=np.float32)
    for j,rows in enumerate(branches):
        padded[j,:len(rows)]=rows
    data=dict(queries=torch.from_numpy(np.asarray(queries)),branches=torch.from_numpy(padded),
              counts=torch.from_numpy(counts),rejected=excluded,ids=FIT_IDS)
    save_checkpoint(path,data)
    return data


def make_encoder():
    return nn.Sequential(nn.Linear(16,48),nn.Tanh(),nn.Linear(48,24))


def objective(q,s,name):
    # Shapes [episodes, ways, samples/views, embedding]. Unit normalized embeddings.
    b,w,n,d=q.shape
    prototypes=s.mean(2)
    distance=(q[:,:,:,None,:]-prototypes[:,None,None,:,:]).square().sum(-1)
    labels=torch.arange(w,device=q.device)[None,:,None].expand(b,w,n)
    proto=F.cross_entropy((-distance/.20).reshape(-1,w),labels.reshape(-1))
    pos=distance.gather(-1,labels[...,None]).squeeze(-1)
    neg=distance.masked_fill(F.one_hot(labels,w).bool(),float("inf")).min(-1).values
    margin=F.relu(.45+pos-neg).mean()
    if name=="proto":
        return proto
    if name=="margin":
        return margin
    all_views=torch.cat((q,s),dim=2)
    v=all_views.shape[2]
    emb=all_views.reshape(b,w*v,d)
    logits=emb@emb.transpose(1,2)/.18
    eye=torch.eye(w*v,dtype=torch.bool,device=q.device)
    class_id=torch.arange(w,device=q.device).repeat_interleave(v)
    positives=(class_id[:,None]==class_id[None,:])&~eye
    logprob=logits-torch.logsumexp(logits.masked_fill(eye,-float("inf")),dim=-1,keepdim=True)
    contrast=-logprob.masked_fill(~positives,0).sum(-1).div(v-1).mean()
    return contrast if name=="contrast" else (proto+2*margin+contrast)/3


def train_metrics(device):
    data=make_meta_data()
    qbank,sbank,counts=[data[k].to(device) for k in ("queries","branches","counts")]
    for kind in LOSSES:
        for seed in SEEDS:
            path=ART/"meta"/f"{kind}_{seed}.json"
            if path.exists():
                load_checkpoint(path,device=torch.device("cpu"))
                continue
            torch.manual_seed(seed)
            net=make_encoder().to(device)
            optimizer=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.0002)
            gen=torch.Generator(device=device).manual_seed(seed+531)
            for _ in range(EPISODES):
                idx=torch.rand(12,len(counts),generator=gen,device=device).argsort(-1)[:,:6]
                iq=torch.randint(qbank.shape[1],(12,6,4),device=device,generator=gen)
                ib=(torch.rand(12,6,generator=gen,device=device)*counts[idx]).long()
                q=F.normalize(net(qbank[idx[:,:,None],iq]),dim=-1)
                s=F.normalize(net(sbank[idx,ib]),dim=-1)
                loss=objective(q,s,kind)
                if not torch.isfinite(loss):
                    raise FloatingPointError(kind)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            save_checkpoint(path,dict(state={k:v.detach().cpu() for k,v in net.state_dict().items()},
                loss=float(loss.detach()),steps=EPISODES,seed=seed,method=kind))
        print("Métrica ajustada",kind,flush=True)


def load_encoders():
    result={}
    for kind in LOSSES:
        rows=[]
        for seed in SEEDS:
            state=load_checkpoint(ART/"meta"/f"{kind}_{seed}.json",device=torch.device("cpu"))["state"]
            rows.append(tuple(state[k].numpy() for k in ("0.weight","0.bias","2.weight","2.bias")))
        result[kind]=rows
    return result


def embedding(x,weights):
    a,b,c,d=weights
    z=np.tanh(x@a.T+b)@c.T+d
    return z/np.maximum(np.linalg.norm(z,axis=-1,keepdims=True),1e-12)


def similarities(q,prototypes,kind,encoders):
    # q [menus,16], prototypes [menus,options,3,16]. Larger is better.
    if kind=="raw":
        observed=q[:,None,8:]>0
        distance=(q[:,None,:8]-prototypes[:,:,:,:8].mean(2))**2
        return -(distance*observed).sum(-1)/np.maximum(observed.sum(-1),1)
    scores=[]
    for weights in encoders[kind]:
        query=embedding(q,weights)[:,None,:]
        center=embedding(prototypes,weights).mean(2)
        scores.append(-((query-center)**2).sum(-1))
    return np.mean(scores,axis=0)
