"""Frozen, independently fitted sensory interfaces for four real input formats."""
from functools import lru_cache
import json

import numpy as np
import torch
from torch import nn
from campaign_r8 import seal,tree
from common53 import ROOT,ART,PROJECT,PANELS,N,check,rng,seed
from experiment import sha
from neurodev_galaxy2.durability import load_checkpoint,save_checkpoint,save_json,worker_lock
from train_r12 import configure

DOMAINS=("text20","har","k49lt","cifar100")
NATIVE=(tuple(range(8)),tuple(range(6)),(0,1,2,4,5,6,7,9),tuple(range(8)))
ARITY=(4,3,2,4)
DATA=PROJECT/"phase3_5"/"data_multidomain"
OUT=ART/"sensors"
UPDATES=180


class Reader(nn.Module):
    def __init__(self,domain,nclass):
        super().__init__()
        self.domain=domain
        if domain=="text20":
            self.net=nn.Sequential(nn.Linear(4096,160),nn.GELU(),nn.Linear(160,nclass))
        elif domain=="har":
            self.net=nn.Sequential(nn.Conv1d(9,32,7,padding=3),nn.GELU(),nn.MaxPool1d(4),
                    nn.Conv1d(32,48,5,padding=2),nn.GELU(),nn.AdaptiveAvgPool1d(4),
                    nn.Flatten(),nn.Linear(192,nclass))
        else:
            c=1 if domain=="k49lt" else 3
            self.net=nn.Sequential(nn.Conv2d(c,24,3,padding=1),nn.GELU(),nn.MaxPool2d(2),
                    nn.Conv2d(24,40,3,padding=1),nn.GELU(),nn.MaxPool2d(2),
                    nn.Conv2d(40,48,3,padding=1),nn.GELU(),nn.AdaptiveAvgPool2d(3),
                    nn.Flatten(),nn.Linear(432,nclass))

    def forward(self,x):
        if self.domain=="text20":
            x=x*16.
        elif self.domain=="har":
            x=x.reshape(-1,9,128)
        elif self.domain=="k49lt":
            x=x.reshape(-1,1,28,28)
        else:
            x=x.reshape(-1,3,32,32)
        return self.net(x.clamp(-7,7))


def selections(k,labels,splits):
    mapping=np.full(int(labels.max())+1,-1,dtype=int)
    mapping[list(NATIVE[k])]=np.arange(len(NATIVE[k]))
    native=mapping[labels]
    groups={key:[] for key in ("fit",*PANELS,"judge_principal","judge_replica")}
    for cls in range(len(NATIVE[k])):
        train=splits["train"][native[splits["train"]]==cls]
        train=rng("sensor-split",k,cls).permutation(train)
        a,b=int(.60*len(train)),int(.80*len(train))
        for key,ix in zip(("fit",*PANELS),(train[:a],train[a:b],train[b:]),strict=True):
            groups[key].extend(ix)
        for p,src in zip(PANELS,("development","validation"),strict=True):
            ix=splits[src]
            groups["judge_"+p].extend(ix[native[ix]==cls])
    result={k:np.sort(v) for k,v in groups.items()}
    combined=np.concatenate(list(result.values()))
    if len(combined)!=len(set(combined)) or any(len(np.unique(native[v]))!=len(NATIVE[k]) for v in result.values()):
        raise ValueError("invalid class coverage or overlapping roles")
    return native,result


def dataset(k):
    directory=DATA/DOMAINS[k]
    m=json.loads((directory/"manifest.json").read_text())
    path=directory/m["prepared_file"]
    if sha(path)!=m["prepared_sha256"]:
        raise ValueError("historical corpus integrity failure")
    data=torch.load(path,weights_only=True,map_location="cpu")
    y,indices=selections(k,data["labels"].numpy(),{s:i.numpy() for s,i in data["splits"].items()})
    return data["features"],y,indices


def weightpath(panel,life,k):
    return OUT/"weights"/f"{panel}_{life}_{k}.json"


def summaries(model,x):
    with torch.inference_mode():
        return torch.cat([model(batch.float()).softmax(1).cpu() for batch in x.split(256)])


def train_one(x,y,panel,life,k,device):
    path=weightpath(panel,life,k)
    if path.exists():
        model=Reader(DOMAINS[k],len(NATIVE[k])).to(device)
        model.load_state_dict(load_checkpoint(path,device=torch.device(device))["state"])
        return model.eval()
    torch.manual_seed(seed("real reader",panel,life,k))
    model=Reader(DOMAINS[k],len(NATIVE[k])).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.01)
    random=rng("sensory batches",panel,life,k)
    indices=[np.flatnonzero(y==c) for c in range(len(NATIVE[k]))]
    labels=torch.as_tensor(y,device=device,dtype=torch.long)
    for _ in range(UPDATES):
        cls=random.integers(len(indices),size=96)
        batch=np.empty(96,dtype=int)
        for c,rows in enumerate(indices):
            mask=cls==c
            batch[mask]=random.choice(rows,size=int(mask.sum()))
        z=model(x[batch].float())
        loss=nn.functional.cross_entropy(z,labels[batch])
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    save_checkpoint(path,dict(state={n:v.detach().cpu() for n,v in model.state_dict().items()},
                              panel=panel,life=life,domain=DOMAINS[k],updates=UPDATES))
    return model.eval()


def encode_all(private=False):
    device=configure()
    with worker_lock(OUT/(".judge.lock" if private else ".fit.lock")):
        if private:
            check(ART/"decisions_seal.json")
        design=OUT/"design.json"
        seal(design,[ROOT/s for s in ("PROTOCOL.md","sensors53.py","common53.py","run.sh")]+
             [DATA/d/"manifest.json" for d in DOMAINS])
        final=OUT/("judges_seal.json" if private else "fit_seal.json")
        if final.exists():
            check(final);return
        stats={}
        for k,d in enumerate(DOMAINS):
            x,y,groups=dataset(k)
            xfit=x[groups["fit"]].to(device)
            yf=y[groups["fit"]]
            stats[d]={key:len(v) for key,v in groups.items()}
            for p in PANELS:
                ix=groups["judge_"+p if private else p]; batch=x[ix].to(device)
                for life in range(N):
                    path=OUT/("judges" if private else "public")/f"{p}_{life}_{k}.json"
                    if path.exists():continue
                    if private and not weightpath(p,life,k).exists():raise ValueError("missing sealed reader")
                    model=train_one(xfit,yf,p,life,k,device)
                    prob=summaries(model,batch)
                    save_checkpoint(path,dict(prob=prob,ids=torch.as_tensor(ix),
                                              y=torch.as_tensor(y[ix]),reader=f"{p}_{life}_{k}"))
            print("Juez" if private else "Sensor",d,flush=True)
        if private:
            seal(final,[ART/"decisions_seal.json",OUT/"fit_seal.json",*tree(OUT/"judges")])
        else:
            path=OUT/"splits.json";save_json(path,dict(counts=stats,device=device,gpu=torch.cuda.get_device_name() if device=="cuda" else None))
            seal(final,[design,path,*tree(OUT/"weights"),*tree(OUT/"public")])


@lru_cache(maxsize=3)
def banks(panel,life,role):
    result=[]
    for k in range(4):
        id_=f"{panel}_{life}_{k}"
        row=load_checkpoint(OUT/role/(id_+".json"),device=torch.device("cpu"))
        assert row["reader"]==id_
        prob=row["prob"].numpy()
        from arena_r9 import features
        code=2*((np.arange(prob.shape[1])[:,None]>>np.arange(3))&1)-1
        margins=prob@code
        result.append((features(*margins.T),prob,row["y"].numpy(),row["ids"].numpy()))
    return result


if __name__=="__main__":
    encode_all()
