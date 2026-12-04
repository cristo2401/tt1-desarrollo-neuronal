from pathlib import Path
import hashlib

import torch

from arena import ARMS, DOMAINS, KNOWN, NOVEL, OUT, ROOT, anchor, episodes, oracle, recipients
from native import Conventional, Recipient, Route, library
from neurodev_galaxy2.durability import load_checkpoint, load_json, save_json, worker_lock
from spatial import fit_ridge, decode
from training import Ensemble, assign, evaluate, train


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def files(paths):
    return {str(p):sha(p) for p in sorted(paths)}


def verify(mapping):
    for p,h in mapping.items():
        if sha(p)!=h:
            raise ValueError(f"Hash distinto en {p}")


def ancestry():
    r3=ROOT.parent/"galaxy_5_2_r3"/"artifacts"/"v2"
    r4=ROOT.parent/"galaxy_5_2_r4"
    parents=[r3/"delivery.json",r4/"artifacts/complete.json",r4/"write_artifacts/complete.json"]
    for path in parents:
        verify(load_json(path)["files"])
    verify(load_json(r3/"protocol_seal.json")["dependencies"])
    return parents


def groups(stage):
    ids=recipients(stage)
    size=3 if stage=="dev" else 4
    return [ids[i:i+size] for i in range(0,len(ids),size)]


def family(ids,stem,lib,device):
    ix=list(range(len(ids)))
    a=[Route(r,"A") for r in ids]
    assign(a,train(a,ids,ix,"A",256,stem+"_A",device))
    s=[Route(r,"SET",lib[0]["row"],parent=m) for r,m in zip(ids,a)]
    assign(s,train(s,ids,ix,"SET",512,stem+"_SET",device))
    return a,s


def grid_models(ids,a,row):
    return [Route(r,"GRID",row,arm,parent=m) for r,m in zip(ids,a) for arm in ARMS]


def samples(ids,role,domain,delay,pairs,device):
    return tuple(torch.stack(col).to(device) for col in zip(*(episodes(r,role,domain,delay,pairs) for r in ids)))


@torch.no_grad()
def score_cal(models,ids,member_ids,device):
    x,y=samples(ids,"cal","known",2,256,device)
    logits,_,_=evaluate(Ensemble(models,device),x,member_ids)
    return (logits.argmax(-1)==y[member_ids]).sum(1).tolist()


def train_all(lib,device):
    choice=OUT/"choice.json"
    if not choice.exists():
        totals=[[] for _ in lib]
        for g,ids in enumerate(groups("dev")):
            stem=f"dev_{g}"
            a,_=family(ids,stem,lib,device)
            members=[i for i in range(len(ids)) for _ in ARMS]
            for j,cand in enumerate(lib):
                models=grid_models(ids,a,cand["row"])
                assign(models,train(models,ids,members,"GRID",384,stem+f"_C{j}",device))
                totals[j].extend(score_cal(models,ids,members,device))
            print("Desarrollo",g+1,"/ 2",flush=True)
        best=max(range(len(lib)),key=lambda i:sum(totals[i]))
        save_json(choice,dict(index=best,hash=lib[best]["hash"],correct=totals,n_each=512))
    best=load_json(choice)["index"]
    for g,ids in enumerate(groups("eval")):
        stem=f"eval_{g}"
        a,_=family(ids,stem,lib,device)
        m=grid_models(ids,a,lib[best]["row"])
        members=[i for i in range(len(ids)) for _ in ARMS]
        train(m,ids,members,"GRID",1024,stem+"_GRID",device)
        train([Conventional(r) for r in ids],ids,list(range(len(ids))),"GRID",1024,stem+"_GRU",device)
        print("Entrenamiento final",g+1,"/ 6",flush=True)


def states(stem):
    return load_checkpoint(OUT/"fits"/stem/"model.json",device=torch.device("cpu"))["members"]


def get_group(g,lib):
    ids=groups("eval")[g]
    stem=f"eval_{g}"
    best=load_json(OUT/"choice.json")["index"]
    a=assign([Route(r,"A") for r in ids],states(stem+"_A"))
    s=assign([Route(r,"SET",lib[0]["row"],parent=m) for r,m in zip(ids,a)],states(stem+"_SET"))
    models=assign(grid_models(ids,a,lib[best]["row"]),states(stem+"_GRID"))
    gru=assign([Conventional(r) for r in ids],states(stem+"_GRU"))
    return ids,a,s,models,gru


@torch.no_grad()
def retention(ids,a,sets,models,device):
    import copy
    logs=[]
    for i,rid in enumerate(ids):
        panels={"A":anchor(rid,"outer"),"SET":episodes(rid,"test","SET",2,512)}
        before={}
        for task,route in (("A",a[i]),("SET",sets[i])):
            before[task]=route.to(device)(panels[task][0].to(device))[0]
        by_arm={}
        for j,arm in enumerate(ARMS):
            model=Recipient(copy.deepcopy(a[i]),copy.deepcopy(sets[i]),models[4*i+j]).to(device)
            by_arm[arm]={}
            for t,(x,y) in panels.items():
                z=model(t,x.to(device))[0]
                assert torch.equal(z,before[t]), (rid,arm,t)
                by_arm[arm][t]=dict(correct=int((z.argmax(1)==y.to(device)).sum()),n=len(y),exact=True)
        logs.append(by_arm)
    return logs


@torch.no_grad()
def evaluate_group(g,lib,device):
    path=OUT/"test"/f"group_{g}.json"
    if path.exists():
        load_json(path)
        return
    ids,a,sets,models,gru=get_group(g,lib)
    old=retention(ids,a,sets,models,device)
    logs=[dict(id=rid,retention=prior,cells={},oracle={}) for rid,prior in zip(ids,old)]
    for batch,members,names in ((models,[i for i in range(len(ids)) for _ in ARMS],list(ARMS)*len(ids)),
                                (gru,list(range(len(ids))),["GRU"]*len(ids))):
        ens=Ensemble(batch,device)
        for domain in DOMAINS:
            for delay in (1,2,4):
                cell=f"{domain}_{delay}"
                x,y=samples(ids,"test",domain,delay,512,device)
                assert torch.equal(x[:,::2,1:],x[:,1::2,1:]) and torch.equal(y[:,::2],1-y[:,1::2])
                z,w,h=evaluate(ens,x,members)
                assert torch.isfinite(z).all() and torch.isfinite(w).all() and torch.isfinite(h).all()
                zz=z.argmax(-1)
                for j,(i,name) in enumerate(zip(members,names)):
                    logs[i]["cells"].setdefault(cell,{})[name]=dict(correct=int((zz[j]==y[i]).sum()),n=len(y[i]))
                if domain=="joint" and delay==2:
                    reset,_,_=evaluate(ens,x,members,"reset")
                    swapped,_,_=evaluate(ens,x,members,"swap")
                    assert torch.equal(reset[:,::2],reset[:,1::2])
                    assert torch.equal(swapped.argmax(-1),zz[:,torch.arange(x.shape[1],device=device)^1])
                    dx,dy=samples(ids,"diag_fit",domain,delay,256,device)
                    _,dw,dh=evaluate(ens,dx,members)
                    for j,(i,name) in enumerate(zip(members,names)):
                        rec=logs[i]["cells"][cell][name]
                        rec.update(reset=int((reset[j].argmax(1)==y[i]).sum()),swap=int((swapped[j].argmax(1)==y[i]).sum()))
                        for k,train_x,test_x in (("write",dw[j],w[j]),("hold",dh[j],h[j])):
                            rec[k]=int((decode(test_x,fit_ridge(train_x,dy[i]))==y[i]).sum())
                        assert rec["reset"]==512 and rec["swap"]+rec["correct"]==1024
                if batch is models:
                    for i in range(len(ids)):
                        logs[i]["oracle"][cell]=int((oracle(x[i])==y[i]).sum())
    save_json(path,dict(rows=logs))


def run():
    device="cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    with worker_lock(OUT/".lock"):
        parents=ancestry()
        code=files(parents+[ROOT/p for p in ("arena.py","native.py","training.py","experiment.py","stats.py","run.sh","PROTOCOL.md")])
        seal=OUT/"protocol.json"
        if not seal.exists():
            save_json(seal,dict(files=code,device=device,torch=str(torch.__version__),gpu=torch.cuda.get_device_name(0) if device=="cuda" else None,
                                known=KNOWN,reserved=NOVEL,development=recipients("dev"),test=recipients("eval")))
        assert load_json(seal)["files"]==code and load_json(seal)["device"]==device
        finished=OUT/"complete.json"
        if finished.exists():
            verify(load_json(finished)["files"])
            print("R5 verificada.",flush=True)
            return
        bank=OUT/"library.json"
        if not bank.exists():
            save_json(bank,dict(candidates=library()))
        lib=load_json(bank)["candidates"]
        lock=OUT/"fit_seal.json"
        if not lock.exists():
            train_all(lib,device)
            save_json(lock,dict(files=files([bank,OUT/"choice.json",seal]+list(p for p in (OUT/"fits").rglob("*") if p.is_file()))))
        verify(load_json(lock)["files"])
        for g in range(len(groups("eval"))):
            evaluate_group(g,lib,device)
            print("Evaluación externa",g+1,"/ 6",flush=True)
        from stats import summarize
        summarize()
        verify(code)
        verify(load_json(lock)["files"])
        ancestry()
        save_json(finished,dict(files=files(p for p in OUT.rglob("*") if p.is_file() and p.name!=".lock")))


if __name__=="__main__":
    run()
