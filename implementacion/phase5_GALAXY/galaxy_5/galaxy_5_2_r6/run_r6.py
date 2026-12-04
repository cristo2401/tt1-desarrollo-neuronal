import copy
from pathlib import Path

import torch
from torch import nn

import arena as old
from channels import ARMS, DOMAINS, OUT, ROOT, SHOTS, Interface, adapt, adjusted, episodes, permute
from experiment import files, verify
from fit import founders, fit, stored
from neurodev_galaxy2.durability import load_json, save_checkpoint, load_checkpoint, save_json, worker_lock
from training import Ensemble, assign, evaluate


R5=ROOT.parent/"galaxy_5_2_r5"
NAMES=("fresh","inherited")


def datasets(ids,role,domain,delay,pairs,device,noise=.30):
    rows=[episodes(rid,role,domain,delay,pairs,noise) for rid in ids]
    return tuple(torch.stack(c).to(device) for c in zip(*rows))


def source():
    for path in (R5/"artifacts/complete.json",R5/"mechanism_artifacts/complete.json",R5/"artifacts/protocol.json"):
        verify(load_json(path)["files"])
    lib=load_json(R5/"artifacts/library.json")["candidates"]
    selected=lib[load_json(R5/"artifacts/choice.json")["index"]]["row"]
    return lib,selected


class Multitask(nn.Module):
    def __init__(self,a,s,grid):
        super().__init__()
        self.a,self.s,self.grid=copy.deepcopy(a),copy.deepcopy(s),grid
        self.a.body=self.s.body=grid.core.body

    def forward(self,task,x,mode="native"):
        return {"A":self.a,"SET":self.s,"GRID":self.grid}[task](x,mode)


def family(name,g,lib,sel,device):
    ids,a,s,base=founders(name,g,lib,sel,device,restore=True)
    return ids,a,s,base


def restored(ids,base,name,g,arm):
    models=[Interface(m,arm,r) for m,r in zip(base,ids)]
    return assign(models,stored(f"{name}_{g}_{arm}")["states"])


def train_groups(lib,sel,device):
    for name in NAMES:
        for g in range(6):
            ids,_,_,base=founders(name,g,lib,sel,device)
            for arm in ARMS:
                models=[Interface(m,arm,r) for m,r in zip(base,ids)]
                fit(models,ids,"continue",768,f"{name}_{g}_{arm}",device)
            print("ajuste",name,g+1,"/ 6",flush=True)


@torch.no_grad()
def calibrate(name,g,lib,sel,device):
    path=OUT/"adapt"/f"{name}_{g}.json"
    if path.exists():
        load_checkpoint(path,device=torch.device("cpu"))
        return
    ids,_,_,base=family(name,g,lib,sel,device)
    xx,yy,_=datasets(ids,"support","joint",2,256,device)
    weights={}
    for arm in ARMS:
        ens=Ensemble(restored(ids,base,name,g,arm),device)
        z,_,h=evaluate(ens,xx,list(range(len(ids))))
        weights[arm]={str(k):torch.stack([adapt(s[:2*k],l[:2*k],y[:2*k]) for s,l,y in zip(h,z,yy)]).cpu() for k in SHOTS if k}
    save_checkpoint(path,dict(ids=ids,weights=weights))


@torch.no_grad()
def test(name,g,lib,sel,device):
    path=OUT/"test"/f"{name}_{g}.json"
    if path.exists():
        load_json(path)
        return
    ids,a,s,base=family(name,g,lib,sel,device)
    coeffs=load_checkpoint(OUT/"adapt"/f"{name}_{g}.json",device=torch.device(device))
    assert coeffs["ids"]==ids
    obs=[dict(id=r,arms={},oracle={}) for r in ids]
    for arm in ARMS:
        models=restored(ids,base,name,g,arm)
        ix=list(range(len(ids)))
        ens=Ensemble(models,device)
        for i,rid in enumerate(ids):
            organism=Multitask(a[i],s[i],models[i]).to(device)
            prior={}
            for task,data,ref in (("A",old.anchor(rid,"r6_outer"),a[i]),("SET",old.episodes(rid,"r6_retention","SET",2,512),s[i])):
                x,y=data
                logits=organism(task,x.to(device))[0]
                assert torch.equal(logits,ref.to(device)(x.to(device))[0])
                prior[task]=[int((logits.argmax(1)==y.to(device)).sum()),len(y)]
            obs[i]["arms"][arm]=dict(retention=prior,zero={},shots={},permutation={})
        cells=[(d,n,.30) for d in DOMAINS for n in (2,4)]+[("joint",2,.60)]
        for domain,delay,noise in cells:
            key=f"{domain}_{delay}" if noise==.30 else "stress"
            x,y,sensors=datasets(ids,"test",domain,delay,512,device,noise)
            assert torch.equal(x[:,::2,1:],x[:,1::2,1:]) and torch.equal(y[:,::2],1-y[:,1::2])
            z,_,h=evaluate(ens,x,ix)
            assert torch.isfinite(z).all() and torch.isfinite(h).all()
            pred=z.argmax(-1)
            for i in ix:
                rec=obs[i]["arms"][arm]
                rec["zero"][key]=int((pred[i]==y[i]).sum())
                if arm=="native":
                    obs[i]["oracle"][key]=int((old.oracle(x[i])==y[i]).sum())
                if key in ("joint_2","known_2"):
                    rec["shots"][key]={"0":rec["zero"][key]}
                    for k in SHOTS[1:]:
                        out=adjusted(z[i],h[i],coeffs["weights"][arm][str(k)][i])
                        rec["shots"][key][str(k)]=int((out==y[i]).sum())
            if key=="joint_2":
                reset,_,_=evaluate(ens,x,ix,"reset")
                swap,_,_=evaluate(ens,x,ix,"swap")
                assert torch.equal(reset[:,::2],reset[:,1::2])
                assert torch.equal(swap.argmax(-1),pred[:,torch.arange(x.size(1),device=device)^1])
                for i in ix:
                    checks=obs[i]["arms"][arm]
                    checks["reset"]=int((reset[i].argmax(-1)==y[i]).sum())
                    checks["swap"]=int((swap[i].argmax(-1)==y[i]).sum())
                    assert checks["reset"]==512 and checks["swap"]+checks["zero"][key]==1024
                for op in ("known","rotate"):
                    other,_,_=evaluate(ens,permute(x,op),ix)
                    for i in ix:
                        delta=(other[i]-z[i]).abs().max().item()
                        obs[i]["arms"][arm]["permutation"][op]=dict(correct=int((other[i].argmax(1)==y[i]).sum()),
                            changed=int((other[i].argmax(1)!=pred[i]).sum()),max_logit_delta=delta)
                        if arm in ("uniform","shared","both"):
                            torch.testing.assert_close(other[i],z[i],atol=2e-4,rtol=2e-4)
                if arm in ("shared","both","uniform"):
                    for i,m in enumerate(models):
                        weights=m.weights(x[i,:,0,:,:47].transpose(-1,-2)).mean(-1)
                        relevant=weights.gather(1,sensors[i,:,None])
                        obs[i]["arms"][arm]["cue_weight"]=float(relevant.mean())
    save_json(path,dict(rows=obs,n=1024))


def seal(path,targets):
    if not path.exists():
        save_json(path,dict(files=files(targets)))
    verify(load_json(path)["files"])


def run():
    device="cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    with worker_lock(OUT/".lock"):
        lib,sel=source()
        cfg=OUT/"protocol.json"
        sources=[ROOT/n for n in ("PROTOCOL.md","run.sh","channels.py","fit.py","run_r6.py","analysis_r6.py")]
        sources+=[R5/"artifacts/complete.json",R5/"artifacts/protocol.json",R5/"mechanism_artifacts/complete.json"]
        if not cfg.exists():
            save_json(cfg,dict(files=files(sources),device=device,gpu=torch.cuda.get_device_name(0) if device=="cuda" else None,
                torch=str(torch.__version__),program=sel["program_sha256"]))
        assert files(sources)==load_json(cfg)["files"] and load_json(cfg)["device"]==device
        finished=OUT/"complete.json"
        if finished.exists():
            verify(load_json(finished)["files"])
            print("R6 verificada.",flush=True)
            return
        trained=OUT/"fit_seal.json"
        if not trained.exists():
            train_groups(lib,sel,device)
        seal(trained,[cfg]+[p for p in (OUT/"fits").rglob("*") if p.is_file()])
        for name in NAMES:
            for g in range(6):
                calibrate(name,g,lib,sel,device)
        seal(OUT/"adapt_seal.json",[trained]+list((OUT/"adapt").glob("*")))
        for name in NAMES:
            for g in range(6):
                test(name,g,lib,sel,device)
                print("externa",name,g+1,"/ 6",flush=True)
        from analysis_r6 import summarize
        summarize()
        source()
        verify(load_json(cfg)["files"])
        verify(load_json(trained)["files"])
        verify(load_json(OUT/"adapt_seal.json")["files"])
        seal(finished,[p for p in OUT.rglob("*") if p.is_file() and p.name!=".lock"])


if __name__=="__main__":
    run()
