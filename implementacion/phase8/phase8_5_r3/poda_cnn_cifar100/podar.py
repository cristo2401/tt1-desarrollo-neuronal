"""Ablación de canales, con parámetros compactados y rutas emparejadas por lote."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from reconstruir import (ARMS, BASE, HERE, ORIGINAL, SEEDS, hashfile, image_tensors, initialize,
                         partition, read_images, read_records, stream, write_json)
from residual import ExpertKind

WIDTHS=(24,48,64)
DOSES=(0.,.03125,.0625,.125,.25,.5,.75,1.)
FULL=[list(range(w)) for w in WIDTHS]
DEVICE=torch.device("cuda")


def ids_hash(a):
    return sha256(np.array(a,dtype="<i8").tobytes()).hexdigest()


def load(arm,seed,pixels,tokens,y,flow,bank):
    stem=HERE/"pesos"/f"{seed}_{arm}"
    info=json.loads(stem.with_suffix(".json").read_text())
    assert hashfile(stem.with_suffix(".pt"))==info["weights_sha256"]
    state=torch.load(stem.with_suffix(".pt"),map_location="cpu",weights_only=True)
    life=initialize(arm,seed,pixels,tokens,y,flow,bank)
    if arm=="original":
        assert state["selector_hash"]==hashfile(BASE)
        for k in state["arch"][1:]:
            life.model.add_expert(ExpertKind(k))
        for key in ("counts","genome","previous","running","descriptors"):
            setattr(life,key,state[key])
    life.model.load_state_dict(state["weights"],strict=True)
    life.model.eval()
    assert sum(p.numel() for p in life.model.parameters())==info["params"]
    return life,info


def batches(life,idx,key):
    return [(life.x[chunk].contiguous(memory_format=torch.channels_last),life.y[chunk],
             life.route(chunk,1.,key+j)[0]) for j,chunk in enumerate(np.array_split(idx,math.ceil(len(idx)/256)))]


class Body:
    def __init__(self,life):
        self.net=life.model
        features=self.net.features if life.modular else self.net
        self.convs=[features[k] for k in (0,4,8)]
        self.norms=[features[k] for k in (1,5,9)]
        self.experts=self.net.experts if life.modular else None
        self.head=self.net.classifier[-1] if life.modular else self.net[-1]

    def readout(self,x,route,mask=None):
        if self.experts is not None:
            x=self.experts[route](x)
        if mask is not None:
            x=x*mask
        return self.head(F.adaptive_avg_pool2d(x,4).flatten(1))

    def masked(self,x,route,masks):
        for i in range(3):
            x=self.convs[i](x)
            x=F.gelu(self.norms[i](x*masks[i]))*masks[i]
            if i<2:
                x=F.max_pool2d(x,2)
        return self.readout(x,route,masks[2])


class CompactConv(nn.Module):
    def __init__(self,conv,norm,ins,outs):
        super().__init__()
        self.conv=nn.Conv2d(len(ins),len(outs),conv.kernel_size,padding=conv.padding,device=DEVICE)
        self.conv.weight.copy_(conv.weight[outs][:,ins])
        self.conv.bias.copy_(conv.bias[outs])
        self.conv.to(memory_format=torch.channels_last)
        self.affine_weight=nn.Parameter(norm.weight[outs].detach().clone())
        self.affine_bias=nn.Parameter(norm.bias[outs].detach().clone())
        self.groups,self.width,self.eps=norm.num_groups,norm.num_channels,norm.eps
        self.register_buffer("ids",torch.as_tensor(outs,device=DEVICE))
        self.all=len(outs)==self.width

    def forward(self,x):
        z=self.conv(x)
        if self.all:
            return F.gelu(F.group_norm(z,self.groups,self.affine_weight,self.affine_bias,self.eps))
        padded=torch.empty((z.shape[0],self.width,*z.shape[2:]),dtype=z.dtype,device=z.device,
                           memory_format=torch.channels_last).zero_()
        padded.index_copy_(1,self.ids,z)
        normalized=F.group_norm(padded,self.groups,eps=self.eps).index_select(1,self.ids)
        affine=normalized*self.affine_weight[None,:,None,None]+self.affine_bias[None,:,None,None]
        return F.gelu(affine).contiguous(memory_format=torch.channels_last)


class Compact(nn.Module):
    def __init__(self,body,kept):
        super().__init__()
        self.empty=not kept[-1]
        if self.empty:
            assert not any(kept)
            self.bias=nn.Parameter(body.head.bias.detach().clone())
            return
        layers=[]
        for i,outs in enumerate(kept):
            ins=kept[i-1] if i else list(range(3))
            layers.append(CompactConv(body.convs[i],body.norms[i],ins,outs))
            if i<2:
                layers.append(nn.MaxPool2d(2))
        self.features=nn.Sequential(*layers)
        self.experts=body.experts
        self.register_buffer("last_ids",torch.as_tensor(kept[-1],device=DEVICE))
        columns=(self.last_ids[:,None]*16+torch.arange(16,device=DEVICE)).flatten()
        self.head=nn.Linear(len(columns),100,device=DEVICE)
        self.head.weight.copy_(body.head.weight[:,columns])
        self.head.bias.copy_(body.head.bias)
        self.full_last=len(kept[-1])==64

    def forward(self,x,route):
        if self.empty:
            return self.bias.expand(len(x),-1)
        feat=self.features(x)
        if self.experts is not None:
            if self.full_last:
                feat=self.experts[route](feat)
            else:
                full=torch.empty((len(x),64,*feat.shape[2:]),device=x.device,dtype=feat.dtype,
                                 memory_format=torch.channels_last).zero_()
                full.index_copy_(1,self.last_ids,feat)
                feat=self.experts[route](full).index_select(1,self.last_ids)
        return self.head(F.adaptive_avg_pool2d(feat,4).flatten(1))


def masks_for(kept):
    masks=[]
    for w,ids in zip(WIDTHS,kept,strict=True):
        mask=torch.zeros(w,device=DEVICE)
        mask[ids]=1
        masks.append(mask[None,:,None,None])
    return masks


def classify(net,batch):
    return torch.cat([net(x,r).argmax(1) for x,_,r in batch])


def importance(body,cal):
    original=masks_for(FULL)
    ref=[F.cross_entropy(body.masked(x,route,original),y,reduction="none") for x,y,route in cal]
    rankings=[]
    for i,width in enumerate(WIDTHS):
        scores=[]
        for channel in range(width):
            masks=[m for m in original]
            masks[i]=masks[i].clone()
            masks[i][:,channel]=0
            losses=[(F.cross_entropy(body.masked(x,route,masks),y,reduction="none")-baseline).clamp_min(0)
                    for (x,y,route),baseline in zip(cal,ref,strict=True)]
            scores.append(torch.cat(losses).mean())
        rankings.append(torch.stack(scores).argsort(stable=True).cpu().tolist())
    return rankings


def retained(order,dose):
    return [sorted(seq[len(seq)-round(len(seq)*(1.-dose)):]) for seq in order]


def random_ranks(seed):
    rng=np.random.default_rng(seed)
    return [rng.permutation(w).tolist() for w in WIDTHS]


def inputs():
    images,labels=read_images("cifar100")
    parts=partition(labels,100)
    pixels,tokens,_=image_tensors(images,parts[0],return_stats=True)
    y=torch.from_numpy(labels).cuda()
    rng=np.random.default_rng(711201)
    cal=np.concatenate([rng.choice(parts[0][labels[parts[0]]==i],10,replace=False) for i in range(100)])
    rng.shuffle(cal)
    assert len(np.unique(np.concatenate([cal,parts[1],parts[2]])))==7000
    assert len(parts[1])==1000 and len(parts[2])==5000
    return labels,parts,pixels,tokens,y,cal


@torch.inference_mode()
def run(mode,arm,seed):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32=False
    labels,parts,pixels,tokens,y,cal=inputs()
    flow=stream(labels,100,seed,mixed=True,steps=256,parts=parts)
    bank=read_records(ORIGINAL/"discovery/evo.jsonl")
    life,info=load(arm,seed,pixels,tokens,y,flow,bank)
    body=Body(life)
    filename=lambda key: HERE/key/f"{seed}_{arm}.json"
    if mode=="calibrar":
        val=batches(life,parts[1],80000)
        vy=torch.cat([b[1] for b in val])
        ranks=importance(body,batches(life,cal,70000))
        val_hits=[]
        for d in DOSES:
            net=Compact(body,retained(ranks,d))
            val_hits.append(int((classify(net,val)==vy).sum()))
        write_json(filename("calibracion"),dict(arm=arm,seed=seed,ranks=ranks,val_hits=val_hits,
                  n=len(vy),cal_hash=ids_hash(cal),val_hash=ids_hash(parts[1]),weights=info["weights_sha256"],
                  protocol=hashfile(HERE/"PROTOCOLO.md")))
        print(mode,arm,seed,val_hits,flush=True)
        return
    selection=json.loads((HERE/"seleccion.json").read_text())
    assert selection[arm]["files"][str(seed)]==hashfile(filename("calibracion"))
    cfg=json.loads(filename("calibracion").read_text())
    assert cfg["weights"]==info["weights_sha256"] and cfg["protocol"]==hashfile(HERE/"PROTOCOLO.md")
    exam=batches(life,parts[2],20000)
    yy=torch.cat([b[1] for b in exam])
    assert np.all(np.bincount(yy.cpu().numpy())==50)
    routes=[int(r) for _,_,r in exam]
    native=lambda x,r:body.net(x,r) if arm=="original" else body.net(x)
    base_pred=classify(native,exam)
    base_hit=base_pred.eq(yy)
    assert abs(base_hit.sum().item()-info["correct"])<=10
    rows=[]
    chosen=None
    endpoint={}
    for j in range(-1,32):
        order=cfg["ranks"] if j<0 else random_ranks(744000+seed*100+j)
        for k,d in enumerate(DOSES):
            kept=retained(order,d)
            if d in endpoint:
                row,hit=endpoint[d]
            else:
                net=Compact(body,kept)
                masks=masks_for(kept)
                # Verify each route in use with the uncompressed masked body, 256 images total or more.
                checked=0
                seen=set()
                err=0.
                for x,_,r in exam:
                    if checked>=256 and r in seen:
                        continue
                    masked=body.masked(x,r,masks)
                    pred=net(x,r)
                    torch.testing.assert_close(pred,masked,rtol=2e-5,atol=2e-4)
                    err=max(err,float((pred-masked).abs().max()))
                    checked+=len(x);seen.add(r)
                pred=classify(net,exam)
                hit=pred.eq(yy)
                count=sum(p.numel() for p in net.parameters())
                if d==0:
                    assert torch.equal(hit,base_hit) and count==info["params"]
                if d==1:
                    assert count==100 and int(hit.sum())==50 and torch.unique(pred).numel()==1
                hits=torch.bincount(yy[hit],minlength=100).cpu().tolist()
                row=dict(dose=d,widths=list(map(len,kept)),params=count,hits=sum(hits),per_class=hits,max_error=err)
                if d in (0,1):
                    endpoint[d]=(row,hit)
            if j<0 and k==selection[arm]["index"]:
                chosen=(hit.float()-base_hit.float()).cpu().numpy()
            rows.append(dict(order=j,**row))
    assert chosen is not None
    out=filename("evaluacion")
    out.parent.mkdir(exist_ok=True)
    np.save(out.with_suffix(".npy"),chosen)
    write_json(out,dict(arm=arm,seed=seed,exam_hash=ids_hash(parts[2]),n=len(yy),routes=routes,
              native_hits=int(base_hit.sum()),historical_hits=info["historical_hits"],rebuilt_training_hits=info["correct"],
              selection=hashfile(HERE/"seleccion.json"),rows=rows))
    print(mode,arm,seed,int(base_hit.sum()),flush=True)


def freeze():
    result={}
    for arm in ARMS:
        files={s:HERE/"calibracion"/f"{s}_{arm}.json" for s in SEEDS}
        states=[json.loads(f.read_text()) for f in files.values()]
        assert all(s["protocol"]==hashfile(HERE/"PROTOCOLO.md") and s["n"]==1000 for s in states)
        chosen=0
        for i in range(1,len(DOSES)):
            if any(s["val_hits"][i] < s["val_hits"][0]-10 for s in states):
                break
            chosen=i
        result[arm]=dict(index=chosen,dose=DOSES[chosen],files={s:hashfile(f) for s,f in files.items()})
    write_json(HERE/"seleccion.json",result)
    print("Dosis elegidas",[(a,result[a]["dose"]) for a in ARMS],flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["calibrar","elegir","evaluar","todo"])
    args=p.parse_args()
    if args.mode=="todo":
        for phase in ("calibrar","elegir","evaluar"):
            if phase=="elegir":
                freeze()
            else:
                for seed in SEEDS:
                    for arm in ARMS:
                        key="calibracion" if phase=="calibrar" else "evaluacion"
                        if not (HERE/key/f"{seed}_{arm}.json").exists():
                            run(phase,arm,seed)
    elif args.mode=="elegir":
        freeze()
    else:
        for seed in SEEDS:
            for arm in ARMS:
                run(args.mode,arm,seed)
