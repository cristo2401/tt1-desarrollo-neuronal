"""Ablación emparejada y compactación física de tres redes de prendas congeladas."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import redes

DOSES = (0, .25, .5, .75, 1.)
CAL_SEED = 12041201
N_RANDOM = 32
CLASSES = ("Camiseta", "Pantalón", "Suéter", "Vestido", "Abrigo", "Sandalia",
           "Camisa", "Zapatilla", "Bolso", "Botín")


def write_json(name, data):
    path = HERE / name
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


class BiasOnly(nn.Module):
    def __init__(self, bias):
        super().__init__()
        self.bias = nn.Parameter(bias.detach().clone(), requires_grad=False)

    def forward(self, x):
        return self.bias.expand(x.shape[0], -1)


def compact(base, indices):
    if not len(indices[0]):
        assert not len(indices[1])
        return BiasOnly(base[5].bias)
    return redes.subset(base, *indices)


def random_path(seed):
    rng = np.random.default_rng(seed)
    orders = [rng.permutation(w) for w in (512, 256)]
    return [[np.sort(order[:round(len(order)*(1-dose))]).tolist() for order in orders]
            for dose in DOSES]


def bootstrap(delta, labels):
    rng = np.random.default_rng(12041203)
    groups = [delta[labels == i] for i in range(10)]
    out = []
    for _ in range(100):
        summed = sum(g[rng.integers(len(g), size=(100, len(g)))].sum(axis=1) for g in groups)
        out.extend(summed * 100 / len(delta))
    return np.quantile(out, [.025, .975]).tolist()


@torch.inference_mode()
def main():
    torch.manual_seed(12041200)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda")
    repo = redes.repository()
    train = repo.dataset("train")
    rng = np.random.default_rng(CAL_SEED)
    cal = np.concatenate([rng.choice(train.indices[train.labels[train.indices] == i],100,replace=False)
                          for i in range(10)])
    x,y = redes.inputs(train,device,cal)
    vx,vy = redes.inputs(repo.dataset("validation"),device)
    design = {}
    fits = []
    for i,run in enumerate(redes.RUNS):
        model,path = redes.from_checkpoint(run)
        model.to(device)
        full = redes.derive(model,x,y,"daño",CAL_SEED)
        levels = [full[redes.DOSES.index(d)] if d < 1 else [[],[]] for d in DOSES]
        val = [redes.accuracy(compact(model,idx)(vx),vy) for idx in levels]
        known = json.loads((path.parent.parent/"summary.json").read_text())["validation"]["accuracy"]*100
        assert abs(val[0]-known)<1e-7
        design[run] = dict(checkpoint_sha256=sha256(path.read_bytes()).hexdigest(),
                           retained=levels, validation=val,
                           random_seeds=[12050000+i*100+j for j in range(N_RANDOM)])
        fits.append(val)
    changes = np.asarray(fits) - np.asarray(fits)[:, :1]
    selected = 0
    for k in range(1,len(DOSES)):
        if (changes[:,k] < -1.-1e-9).any():
            break
        selected=k
    write_json("seleccion.json",dict(selected_dose=DOSES[selected],runs=design,
               calibration_sha256=sha256(cal.astype("<i8").tobytes()).hexdigest(),
               split_sha256=repo.manifest.split_hash, protocol_sha256=sha256((HERE/"PROTOCOLO.md").read_bytes()).hexdigest()))
    print("Selección por validación:", DOSES[selected],flush=True)

    meta = repo.dataset("meta")
    assert len(meta.indices)==9000 and not np.intersect1d(cal,meta.indices).size
    mx,my = redes.inputs(meta,device)
    labels = my.cpu().numpy()
    assert np.all(np.bincount(labels,minlength=10)==900)
    rows=[]
    difference=[]
    totals={}
    for run in redes.RUNS:
        base,_ = redes.from_checkpoint(run)
        base.to(device)
        pred0 = base(mx).argmax(1)
        base_hit = pred0.eq(my)
        methods=[("daño",0,design[run]["retained"])]
        methods.extend(("azar",j,random_path(seed)) for j,seed in enumerate(design[run]["random_seeds"]))
        for method,order,levels in methods:
            for k,(dose,idx) in enumerate(zip(DOSES,levels,strict=True)):
                net=compact(base,idx)
                count=sum(p.numel() for p in net.parameters())
                w1,w2=[round(w*(1.-dose)) for w in (512,256)]
                assert [len(ii) for ii in idx]==[w1,w2] and count==785*w1+(w1+1)*w2+(w2+1)*10
                if k:
                    assert all(set(a).issubset(b) for a,b in zip(idx,levels[k-1],strict=True))
                totals[k]=count
                dense=redes.subset(base,*idx,masked=True)
                probe=mx[:256]
                discrepancy=(net(probe)-dense(probe)).abs().max().item()
                assert discrepancy<1e-4,(method,dose,discrepancy)
                pred=net(mx).argmax(1)
                hit=pred.eq(my)
                if k==0:
                    assert torch.equal(pred,pred0)
                if dose==1:
                    assert count==10 and torch.all(pred==base[5].bias.argmax()) and hit.sum().item()==900
                if method=="daño" and k==selected:
                    difference.append((hit.float()-base_hit.float()).cpu().numpy())
                h=hit.cpu().numpy()
                class_hits=np.bincount(labels,weights=h.astype(int),minlength=10).astype(int)
                rows.append(dict(run=run,method=method,order=order,dose=dose,hits=int(h.sum()),
                                 class_hits=class_hits.tolist(),params=count,max_logit_error=discrepancy))
        print(run,"verificado",flush=True)
    def stats(method,dose):
        rr=[r for r in rows if r["method"]==method and r["dose"]==dose]
        assert len(rr)==len(redes.RUNS)*(N_RANDOM if method=="azar" else 1)
        perclass=100.*np.mean([r["class_hits"] for r in rr],axis=0)/900
        global_acc=np.mean([r["hits"] for r in rr])/90
        assert np.isclose(perclass.mean(),global_acc)
        return dict(accuracy=float(global_acc),by_class=perclass.tolist())
    summary=[]
    for k,dose in enumerate(DOSES):
        summary.append(dict(dose=dose,params=totals[k],damage=stats("daño",dose),random=stats("azar",dose)))
    delta=np.mean(difference,axis=0)
    assert np.isclose(delta.mean()*100,summary[selected]["damage"]["accuracy"]-summary[0]["damage"]["accuracy"],atol=1e-5)
    out=dict(n=len(labels),classes=CLASSES,selected_index=selected,selected_delta_ci=bootstrap(delta,labels),
             selection_sha256=sha256((HERE/"seleccion.json").read_bytes()).hexdigest(),
             evaluation_index_sha256=sha256(np.asarray(meta.indices,dtype="<i8").tobytes()).hexdigest(),
             n_checkpoints=len(redes.RUNS),n_random=N_RANDOM,summary=summary,rows=rows)
    write_json("resultados.json",out)
    print([(r["dose"],round(r["damage"]["accuracy"],3),round(r["random"]["accuracy"],3),r["params"]) for r in summary])
    print("IC de la variación al nivel elegido:",out["selected_delta_ci"])

if __name__=="__main__":
    main()
