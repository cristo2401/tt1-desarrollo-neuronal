import copy

import torch

import arena as old
from channels import episodes as single
from cue_model import CueRoute
from experiment import files,verify
from fit_r7 import panel,restore,train_group
from neurodev_galaxy2.durability import load_json,save_json,worker_lock
import run_r6 as r6
from scenes import ARMS,DOMAINS,KNOWN,NOVEL,OUT,ROOT,measures,oracle,pad_old,scenes
from spatial import decode,fit_ridge
from training import Ensemble,evaluate


def ancestry():
    paths=[r6.ROOT/"artifacts/complete.json",r6.ROOT/"artifacts/protocol.json",r6.ROOT/"sensor_artifacts/complete.json"]
    for p in paths:
        verify(load_json(p)["files"])
    return paths,r6.source()


def parents(name,g,library,selected,device):
    ids,a,s,grid=r6.family(name,g,library,selected,device)
    return ids,a,s,r6.restored(ids,grid,name,g,"shared")


def create(base,ids,arm):
    return [CueRoute(m,arm,r) for m,r in zip(base,ids)]


def datasets(ids,role,domain,delay,n,device,**kwargs):
    return tuple(torch.stack(col).to(device) for col in zip(*(scenes(r,role,domain,delay,n,**kwargs) for r in ids)))


def train(library,selected,device):
    for name in ("fresh","inherited"):
        groups_per_batch=3 if name=="fresh" else 6
        for start in range(0,6,groups_per_batch):
            groups=list(range(start,start+groups_per_batch))
            shards=[parents(name,g,library,selected,device) for g in groups]
            ids=[r for block in shards for r in block[0]]
            base=[m for block in shards for m in block[3]]
            per_group=len(shards[0][0])
            needed=[arm for arm in ARMS if any(not (OUT/"fits"/f"{name}_{g}_{arm}"/"model.json").exists() for g in groups)]
            if needed:
                panels={(replay,d):panel(ids,replay,d,device) for replay in (False,True) for d in (1,2)}
                for arm in needed:
                    train_group(create(base,ids,arm),ids,name,groups,per_group,arm,panels,device)
                    print("Ajustes",name,groups,arm,flush=True)
                del panels


@torch.no_grad()
def retention(rid,m,base,a,s,device):
    rec={}
    # Normal task switch uses the same body as the fitted instructable branch.
    legacy=r6.Multitask(a,s,m.base).to(device)
    for task,data,ref in (("A",old.anchor(rid,"r7_external"),a),("SET",old.episodes(rid,"r7_external","SET",2,512),s)):
        x,y=data
        z=legacy(task,x.to(device))[0]
        assert torch.equal(z,ref.to(device)(x.to(device))[0])
        rec[task]=dict(correct=int((z.argmax(1)==y.to(device)).sum()),n=len(y),identical=True)
    for d in ("known","joint"):
        xx,y,_=single(rid,"r7_retention",d,2,512)
        x,y=xx.to(device),y.to(device)
        before=base.to(device)(x)[0].argmax(1)
        after=m(pad_old(x))[0].argmax(1)
        rec[d]=dict(before=int((before==y).sum()),after=int((after==y).sum()),n=len(y))
    return rec


@torch.no_grad()
def test(name,g,library,selected,device):
    path=OUT/"test"/f"{name}_{g}.json"
    if path.exists():
        load_json(path)
        return
    ids,a,s,base=parents(name,g,library,selected,device)
    logs=[dict(id=rid,arms={},oracle={}) for rid in ids]
    ix=list(range(len(ids)))
    for arm in ARMS:
        models=restore(create(base,ids,arm),ids,name,g,arm)
        ens=Ensemble(models,device)
        for i in ix:
            logs[i]["arms"][arm]=dict(cells={},controls={},retention=retention(ids[i],models[i],base[i],a[i],s[i],device))
        cells=[(d,k,.30,False) for d in DOMAINS for k in (2,4)]+[("joint",2,.60,False),("joint",2,.30,True)]
        for domain,delay,noise,hard in cells:
            key="similar" if hard else ("noise" if noise>.30 else f"{domain}_{delay}")
            x,y,other,target,competitor=datasets(ids,"test",domain,delay,256,device,noise=noise,hard=hard)
            zz,w,h=evaluate(ens,x,ix)
            if not all(torch.isfinite(v).all() for v in (zz,w,h)):
                raise FloatingPointError((name,g,arm,key))
            pred=zz.argmax(-1)
            for i in ix:
                logs[i]["arms"][arm]["cells"][key]=measures(pred[i],y[i])
                if arm=="blind":
                    assert torch.equal(pred[i,::2],pred[i,1::2])
                    logs[i]["oracle"][key]=measures(oracle(x[i]),y[i])
            if key!="joint_2":
                continue
            # Differ only in the request. QUERY and all intervening signals are identical.
            assert torch.equal(x[:,::2,:,:,:48],x[:,1::2,:,:,:48]) and (x[:,:,1:,:,48]==0).all()
            xm=x.clone()
            xm[...,48]=0
            unrequested=evaluate(ens,xm,ix)[0].argmax(-1)
            swap=evaluate(ens,x,ix,"swap")[0].argmax(-1)
            reset=evaluate(ens,x,ix,"reset")[0].argmax(-1)
            assert torch.equal(swap,pred[:,torch.arange(x.shape[1],device=device)^1])
            assert torch.equal(unrequested[:,::2],unrequested[:,1::2])
            assert torch.equal(reset.unflatten(1,(-1,8)),reset[:,::8,None].expand(-1,-1,8))
            dx,dy,do,_,_=datasets(ids,"probe_train","joint",2,128,device)
            _,dw,dh=evaluate(ens,dx,ix)
            for i,m in enumerate(models):
                values={}
                for t,label,read in (("write_target",dy[i],dw[i]),("hold_target",dy[i],dh[i]),
                                     ("write_other",do[i],dw[i]),("hold_other",do[i],dh[i])):
                    state=w[i] if t.startswith("write") else h[i]
                    truth=y[i] if t.endswith("target") else other[i]
                    values[t]=int((decode(state,fit_ridge(read,label))==truth).sum())
                weights=m.weights(x[i,:,0,:,:47].transpose(-1,-2),x[i,:,0,:,48]).mean(-1)
                target_w=weights.gather(1,target[i,:,None]).flatten()
                other_w=weights.gather(1,competitor[i,:,None]).flatten()
                prefer=(target_w>other_w).unflatten(0,(-1,2))
                values.update(target_mass=float(target_w.mean()),other_mass=float(other_w.mean()),
                    preference_tracks=float(prefer.all(1).double().mean()),
                    reset=measures(reset[i],y[i]),cue_swap=measures(swap[i],y[i]),
                    no_cue=measures(unrequested[i],y[i]))
                logs[i]["arms"][arm]["controls"]=values
    save_json(path,dict(rows=logs))


def run():
    device="cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    with worker_lock(OUT/".lock"):
        paths,(lib,sel)=ancestry()
        cfg=OUT/"protocol.json"
        sources=paths+[ROOT/k for k in ("run.sh","PROTOCOL.md","scenes.py","cue_model.py","fit_r7.py","run_r7.py","stats_r7.py")]
        if not cfg.exists():
            save_json(cfg,dict(files=files(sources),device=device,gpu=torch.cuda.get_device_name(0) if device=="cuda" else None,
                torch=str(torch.__version__),train_patterns=KNOWN.tolist(),test_patterns=NOVEL.tolist()))
        assert files(sources)==load_json(cfg)["files"] and device==load_json(cfg)["device"]
        done=OUT/"complete.json"
        if done.exists():
            verify(load_json(done)["files"])
            print("Entrega R7 verificada.",flush=True)
            return
        frozen=OUT/"fit_seal.json"
        if not frozen.exists():
            train(lib,sel,device)
        r6.seal(frozen,[cfg]+[p for p in (OUT/"fits").rglob("*") if p.is_file()])
        for name in ("fresh","inherited"):
            for g in range(6):
                test(name,g,lib,sel,device)
                print("Evaluación",name,g+1,"/ 6",flush=True)
        from stats_r7 import summarize
        summarize()
        ancestry()
        verify(load_json(frozen)["files"])
        verify(load_json(cfg)["files"])
        r6.seal(done,[p for p in OUT.rglob("*") if p.is_file() and p.name!=".lock"])


if __name__=="__main__":
    run()
