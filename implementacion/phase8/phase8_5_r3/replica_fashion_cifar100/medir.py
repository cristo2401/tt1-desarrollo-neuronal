"""Réplica emparejada de poda estructurada en dos conjuntos de imágenes."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OLD = HERE.parent / "experimento_fashion_mnist"
sys.path.insert(0, str(OLD))
import experimento as fashion
from experimento import redes
for phase in ("phase2", "phase3", "phase3_5"):
    sys.path.insert(0, str(ROOT / phase / "src"))
from neurodev_phase35.data.multidomain import PreparedPartitions
from neurodev_phase35.experiments.checkpoint import restore_model

DOSES = fashion.DOSES
DEVICE = torch.device("cuda")
CIFAR = ROOT / "phase3_5"
FASHION_RUNS = redes.RUNS


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def index_hash(indices):
    return sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)+"\n")
    tmp.replace(path)


def stratified(train, labels, classes, seed):
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.choice(train[labels[train]==i],100,replace=False) for i in range(classes)])


def fashion_inputs():
    repo = redes.repository()
    train = repo.dataset("train")
    old_cal = stratified(train.indices,train.labels,10,fashion.CAL_SEED)
    previous = json.loads((OLD/"seleccion.json").read_text())
    assert index_hash(old_cal)==previous["calibration_sha256"]
    cal = stratified(np.setdiff1d(train.indices,old_cal),train.labels,10,62041207)
    valid = repo.dataset("validation")
    exam_idx = np.asarray(repo.manifest.meta_indices)
    assert not np.intersect1d(cal,old_cal).size
    def exam():
        return redes.inputs(repo.dataset("meta"),DEVICE)
    def model(run):
        net,path=redes.from_checkpoint(run)
        published=json.loads((path.parent.parent/"summary.json").read_text())
        assert digest(path)==previous["runs"][run]["checkpoint_sha256"]
        return net.to(DEVICE).eval(),path,published["validation"]["accuracy"]
    return (list(FASHION_RUNS),list(fashion.CLASSES),cal,np.asarray(valid.indices),exam_idx,
            redes.inputs(train,DEVICE,cal),redes.inputs(valid,DEVICE),exam,model)


def cifar_inputs():
    data=PreparedPartitions.load(CIFAR/"data_multidomain/cifar100/manifest.json")
    splits={k:v.numpy() for k,v in data.split_indices.items()}
    cal=stratified(splits["train"],data.labels.numpy(),100,62041208)
    def batch(indices):
        return data.features[indices].to(DEVICE, dtype=torch.float32), data.labels[indices].to(DEVICE, dtype=torch.long)
    registry=json.loads((CIFAR/"artifacts/multidomain/canonical_registry.json").read_text())["runs"]
    runs=[registry[f"cifar100:{s}:ADAPTIVE"] for s in range(4101,4106)]
    by_id={r["run_id"]:r for r in runs}
    def model(run):
        path=CIFAR/"runs_multidomain"/run/"final.pt"
        info=path.parent/"summary.json"
        assert digest(info)==by_id[run]["summary_sha256"]
        summary=json.loads(info.read_text())
        net,payload=restore_model(path,DEVICE)
        assert net.second_hidden is None and not len(net.blocks) and torch.all(net.hidden_mask==1)
        assert net.hidden_width in (256,512) and payload["global_step"]==12000
        return net.eval(),path,summary["validation_accuracy"]
    names=(ROOT/"phase1/data/cifar100/extracted/cifar-100-binary/fine_label_names.txt").read_text().splitlines()
    assert len(names)==100
    return (list(by_id),names,cal,splits["development"],splits["validation"],batch(cal),
            batch(splits["development"]),lambda:batch(splits["validation"]),model)


def cifar_rank(base,x,y,doses):
    hidden=base.activation(base.hidden(x))
    ids=torch.arange(base.hidden_width,device=x.device)
    path={0:[ids.cpu().tolist()]}
    for dose in (.125,.25,.5,.75):
        if all(d in path for d in doses if d!=1):
            break
        h=hidden[:,ids]
        w=base.output.weight[:,ids]
        logits=F.linear(h,w,base.output.bias)
        loss=F.cross_entropy(logits,y,reduction="none")
        harms=[]
        for sl in torch.arange(len(ids),device=x.device).split(8):
            contrib=h[:,sl].T[:,:,None]*w[:,sl].T[:,None,:]
            without=logits[None,:,:]-contrib
            lost=F.cross_entropy(without.flatten(0,1),y.repeat(len(sl)),reduction="none")
            harms.append((lost.reshape(-1,len(y))-loss).clamp_min(0).mean(1))
        ranking=torch.cat(harms).argsort(stable=True)
        for level in doses:
            if level not in path and level <= dose:
                drop=len(ids)-round(base.hidden_width*(1-level))
                path[level]=[ids[ranking[drop:]].sort().values.cpu().tolist()]
        cut=len(ids)-round(base.hidden_width*(1-dose))
        ids=ids[ranking[cut:]].sort().values
    path[1.]=[[]]
    return [path[d] for d in doses]


def cifar_compact(base, indices):
    ids=indices[0]
    if not ids:
        return fashion.BiasOnly(base.output.bias)
    a=nn.Linear(base.hidden.in_features,len(ids),device=DEVICE)
    b=nn.Linear(len(ids),base.classes,device=DEVICE)
    a.weight.copy_(base.hidden.weight[ids])
    a.bias.copy_(base.hidden.bias[ids])
    b.weight.copy_(base.output.weight[:,ids])
    b.bias.copy_(base.output.bias)
    return nn.Sequential(nn.Flatten(),a,nn.ReLU(),b).eval()


def permutation(widths,seed,doses):
    rng=np.random.default_rng(seed)
    orders=[rng.permutation(w) for w in widths]
    return [[np.sort(p[:round(len(p)*(1-d))]).tolist() for p in orders] for d in doses]


def bootstrap(changes,labels,classes,seed):
    changes=np.asarray(changes).mean(0)
    samples=np.zeros(10000)
    rng=np.random.default_rng(seed)
    for i in range(classes):
        g=changes[labels==i]
        samples+=g[rng.integers(len(g),size=(len(samples),len(g)))].sum(1)
    return np.quantile(samples*100/len(labels),[.025,.975]).tolist()


@torch.inference_mode()
def measure(dataset):
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(2)
    torch.manual_seed(62041200)
    is_fashion=dataset=="fashion"
    fine=dataset=="cifar100_fina"
    doses=(0.,.01,.025,.05,.10,.125,.15,.20,.25) if fine else DOSES
    run_ids,names,cal,valid,exam_idx,(cx,cy),(vx,vy),open_exam,load=(
        fashion_inputs() if is_fashion else cifar_inputs())
    classes=len(names)
    assert len(set(np.concatenate([cal,valid,exam_idx])))==len(cal)+len(valid)+len(exam_idx)
    assert np.all(np.bincount(cy.cpu().numpy(),minlength=classes)==100)
    compact=fashion.compact if is_fashion else cifar_compact
    choice={}
    for n,run in enumerate(run_ids):
        base,path,known=load(run)
        widths=[512,256] if is_fashion else [base.hidden_width]
        if is_fashion:
            previous=redes.derive(base,cx,cy,"daño",62041207)
            paths=[previous[redes.DOSES.index(d)] if d<1 else [[],[]] for d in DOSES]
        else:
            paths=cifar_rank(base,cx,cy,doses)
            if fine:
                primary=json.loads((HERE/"cifar100_seleccion.json").read_text())["runs"][run]
                assert paths[-1]==primary["retained"][1]
        val=[redes.accuracy(compact(base,ids)(vx),vy) for ids in paths]
        assert abs(val[0]-redes.accuracy(base(vx),vy))<1e-8
        if is_fashion:
            assert abs(val[0]-known*100)<.001
        choice[run]=dict(widths=widths,retained=paths,validation=val,
                         random_seeds=[(62100000 if is_fashion else 62200000)+100*n+j for j in range(32)],
                         checkpoint=digest(path))
    at=0
    for k in range(1,len(doses)):
        if any(v["validation"][k]-v["validation"][0]<-1-1e-8 for v in choice.values()):
            break
        at=k
    sel=HERE/f"{dataset}_seleccion.json"
    save(sel,dict(dataset=dataset,calibration=index_hash(cal),validation=index_hash(valid),exam=index_hash(exam_idx),
                  protocol=digest(HERE/"PROTOCOLO.md"),addendum=digest(HERE/"AMPLIACION.md") if fine else None,selected_index=at,runs=choice))
    print(dataset,"dosis fijada en validación",doses[at],flush=True)
    mx,my=open_exam()
    labels=my.cpu().numpy()
    counts=np.bincount(labels,minlength=classes)
    assert counts.min()==counts.max() and len(labels)==len(exam_idx)
    rows=[]
    changes=[]
    for run in run_ids:
        base,path,known=load(run)
        cfg=choice[run]
        assert digest(path)==cfg["checkpoint"]
        baseline=base(mx).argmax(1)
        if not is_fashion:
            assert abs((baseline==my).double().mean().item()-known)<1e-7
        sets=[("damage",-1,cfg["retained"])]
        sets.extend(("random",seed,permutation(cfg["widths"],seed,doses)) for seed in cfg["random_seeds"])
        probe=mx[:256]
        if not is_fashion:
            hidden=base.activation(base.hidden(probe))
        for method,seed,order in sets:
            for k,(d,ids) in enumerate(zip(doses,order,strict=True)):
                assert [len(group) for group in ids]==[round(w*(1-d)) for w in cfg["widths"]]
                if k:
                    assert all(set(a)<=set(b) for a,b in zip(ids,order[k-1],strict=True))
                net=compact(base,ids)
                params=sum(p.numel() for p in net.parameters())
                if is_fashion:
                    a,b=map(len,ids)
                    expected=785*a+(a+1)*b+(b+1)*classes
                    masked=redes.subset(base,*ids,masked=True)(probe)
                else:
                    a=len(ids[0])
                    expected=(base.input_features+1+classes)*a+classes
                    mask=torch.zeros_like(base.hidden_mask)
                    mask[ids[0]]=1
                    masked=base.output(hidden*mask)
                assert params==expected
                torch.testing.assert_close(net(probe),masked,rtol=2e-5,atol=1e-4)
                pred=net(mx).argmax(1)
                hit=(pred==my)
                if k==0:
                    assert torch.equal(pred,baseline)
                if d==1.:
                    assert len(torch.unique(pred))==1 and hit.sum().item()==counts[0] and params==classes
                if method=="damage" and k==at:
                    changes.append(hit.cpu().numpy().astype(float)-(baseline==my).cpu().numpy())
                hits=np.bincount(labels,weights=hit.cpu().numpy(),minlength=classes).astype(int)
                rows.append(dict(run=run,method=method,seed=seed,dose=d,params=params,
                                 correct=int(hits.sum()),class_hits=hits.tolist()))
        print(dataset,run,"verificado",flush=True)

    summary=[]
    for d in doses:
        result={"dose":d}
        for method in ("damage","random"):
            group=[r for r in rows if r["dose"]==d and r["method"]==method]
            assert len(group)==len(run_ids)*(32 if method=="random" else 1)
            perclass=np.mean([r["class_hits"] for r in group],axis=0)*100/counts
            pct=100*np.mean([r["correct"] for r in group])/len(labels)
            assert np.isclose(pct,perclass.mean())
            result[method]=dict(accuracy=pct,by_class=perclass.tolist())
            if method=="damage":
                result["params"]=[r["params"] for r in group]
        summary.append(result)
    save(HERE/f"{dataset}_resultados.json",dict(dataset=dataset,classes=names,examples=len(labels),
         selection_hash=digest(sel),selected_index=at,ci=bootstrap(changes,labels,classes,62041300+classes),
         n_models=len(run_ids),random_orders_per_model=32,summary=summary,rows=rows))
    print(dataset,[(r["dose"],round(r["damage"]["accuracy"],3),round(r["random"]["accuracy"],3)) for r in summary],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("dataset",choices=("fashion","cifar100","cifar100_fina"))
    measure(parser.parse_args().dataset)
