"""Poda estructurada de tres MLP de Phase 1 ya entrenadas."""
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "phase1/src"))
from neurodev.models import build_model, build_mlp_architecture
from neurodev.tasks.fashion_mnist import FashionMNISTRepository

OUT = HERE / "artifacts"
RUNS = ("run_1787189438692_9a9768568982", "run_1787189682513_ed82df81c2d4", "run_1787189705822_751e621484f8")
DOSES = (0, .125, .25, .5, .75, .875)
METHODS = ("daño", "magnitud", "azar")


def write(name, data):
    dest = OUT / name
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(dest)


def repository():
    data = ROOT / "phase1/data/fashion-mnist"
    return FashionMNISTRepository(data, data / "splits/seed_20260819.json")


def inputs(dataset, device, take=None):
    idx = dataset.indices if take is None else take
    return (torch.as_tensor(dataset.images[idx], device=device).float().reshape(-1,784)/255.,
            torch.as_tensor(dataset.labels[idx], device=device).long())


def from_checkpoint(run):
    path = ROOT / "phase1/runs" / run / "checkpoints/step_006580.pt"
    payload = torch.load(path, weights_only=False, map_location="cpu")
    spec = build_mlp_architecture("large")
    assert spec.architecture_hash == payload["architecture_hash"]
    model = build_model(spec)
    model.load_state_dict({key.removeprefix("model."):v for key,v in payload["model_state"].items()})
    assert [type(m) for m in model] == [nn.Flatten,nn.Linear,nn.ReLU,nn.Linear,nn.ReLU,nn.Linear]
    return model.eval(), path


def subset(model, first, second, *, masked=False):
    a,b,c = (m for m in model if isinstance(m,nn.Linear))
    i = torch.as_tensor(first,device=a.weight.device,dtype=torch.long)
    j = torch.as_tensor(second,device=a.weight.device,dtype=torch.long)
    if masked:
        net = deepcopy(model)
        # Anular las columnas salientes equivale a suprimir esas activaciones.
        net[3].weight[:,~torch.isin(torch.arange(a.out_features, device=i.device),i)] = 0
        net[5].weight[:,~torch.isin(torch.arange(b.out_features, device=i.device),j)] = 0
    else:
        sizes = [(a.in_features,len(i)),(len(i),len(j)),(len(j),c.out_features)]
        layers = [nn.Linear(x,y,device=a.weight.device) for x,y in sizes]
        for layer,weight,bias in zip(layers,(a.weight[i],b.weight[j][:,i],c.weight[:,j]),
                                    (a.bias[i],b.bias[j],c.bias),strict=True):
            layer.weight.copy_(weight)
            layer.bias.copy_(bias)
        net = nn.Sequential(nn.Flatten(),layers[0],nn.ReLU(),layers[1],nn.ReLU(),layers[2])
    return net.eval()


def importance(model, x, y, layer, method, rng):
    incoming, outgoing = (model[1],model[3]) if layer==1 else (model[3],model[5])
    width = incoming.out_features
    if method == "azar":
        return rng.permutation(width)
    if method == "magnitud":
        scale = (incoming.weight.square().sum(1)+incoming.bias.square()).sqrt()
        return (scale*outgoing.weight.norm(dim=0)).argsort(stable=True).cpu().numpy()
    h1 = model[1](x).relu()
    z2 = model[3](h1)
    h2 = z2.relu()
    logits = model[5](h2)
    original = F.cross_entropy(logits,y,reduction="none")
    h, base = (h1,z2) if layer==1 else (h2,logits)
    scores = []
    for start in range(0,width,16):
        sl = slice(start,start+16)
        delta = h[:,sl].T.unsqueeze(2) * outgoing.weight[:,sl].T[:,None,:]
        without = base.unsqueeze(0) - delta
        if layer==1:
            without = model[5](without.relu())
        errors = F.cross_entropy(without.flatten(0,1),y.repeat(without.size(0)),reduction="none")
        scores.append((errors.view(-1,len(y))-original).clamp_min(0).mean(dim=1))
    return torch.cat(scores).argsort(stable=True).cpu().numpy()


def derive(model, x, y, method, seed):
    rng = np.random.default_rng(seed)
    indices = [np.arange(512),np.arange(256)]
    path = []
    for dose in DOSES:
        for layer, width in enumerate((512,256),1):
            cut = len(indices[layer-1]) - round(width*(1-dose))
            if cut:
                current = subset(model,*indices)
                ranking = importance(current,x,y,layer,method,rng)
                indices[layer-1] = np.sort(indices[layer-1][ranking[cut:]])
        path.append([v.tolist() for v in indices])
    return path


def accuracy(logits, labels):
    return (logits.argmax(1)==labels).double().mean().item()*100


def state_size(model):
    stream = BytesIO()
    torch.save(model.state_dict(),stream)
    return len(stream.getvalue())


@torch.inference_mode()
def main():
    device = "cuda"
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    repo = repository()
    train = repo.dataset("train")
    rng = np.random.default_rng(8531001)
    ix = np.concatenate([rng.choice(train.indices[train.labels[train.indices]==i],100,replace=False) for i in range(10)])
    x,y = inputs(train,device,ix)
    vx,vy = inputs(repo.dataset("validation"),device)
    design, validation = {}, {}
    for seed,run in enumerate(RUNS):
        model,path = from_checkpoint(run)
        model.to(device)
        base = accuracy(model(vx),vy)
        published = json.loads((path.parent.parent/"summary.json").read_text())["validation"]["accuracy"]*100
        assert abs(base-published)<1e-7,(base,published)
        design[run] = dict(checkpoint=sha256(path.read_bytes()).hexdigest(),paths={})
        validation[run] = {}
        for method in METHODS:
            torch.cuda.synchronize()
            start = time.perf_counter()
            levels = derive(model,x,y,method,8532000+seed)
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-start
            design[run]["paths"][method] = levels
            validation[run][method] = dict(accuracy=[accuracy(subset(model,*idx)(vx),vy) for idx in levels],
                                           ranking_seconds=elapsed)
    best = 0
    for k in range(1,len(DOSES)):
        if all(v["daño"]["accuracy"][k]>=v["daño"]["accuracy"][0]-1-1e-9 for v in validation.values()):
            best=k
        else:
            break
    write("seleccion.json",dict(runs=design,validation=validation,selected=DOSES[best],
        calibration_sha256=sha256(ix.astype("<i8").tobytes()).hexdigest(),dataset=repo.dataset_hash,
        split=repo.manifest.split_hash,protocol=sha256((HERE/"PROTOCOLO.md").read_bytes()).hexdigest()))
    # Se abre meta una vez fijados índices de todas las capas y la elección por validación.
    mx,my = inputs(repo.dataset("meta"),device)
    labels = my.cpu().numpy()
    sample_deltas, rows = [], []
    for run in RUNS:
        ref,_ = from_checkpoint(run)
        ref.to(device)
        baseline = ref(mx).argmax(1)
        correct0 = (baseline==my).cpu().numpy()
        for method in METHODS:
            for dose,indices in zip(DOSES,design[run]["paths"][method], strict=True):
                net = subset(ref,*indices)
                dense = subset(ref,*indices,masked=True)
                pred = net(mx)
                deviation = (pred-dense(mx)).abs().max().item()
                assert deviation<.0001, deviation
                correct = (pred.argmax(1)==my).cpu().numpy()
                delta = correct.astype(float)-correct0.astype(float)
                layers = [m for m in net if isinstance(m,nn.Linear)]
                rows.append(dict(run=run,method=method,dose=dose,accuracy=100*float(correct.mean()),
                    class_delta=[100*float(delta[labels==i].mean()) for i in range(10)],max_error=deviation,
                    params=sum(p.numel() for p in net.parameters()),mac=sum(m.weight.numel() for m in layers),
                    disk=state_size(net)))
                if method=="daño" and dose==DOSES[best]:
                    sample_deltas.append(delta)
                    if run==RUNS[0]:
                        torch.save(net.cpu().state_dict(),OUT/"modelo_compacto.pt")
    mean_delta = np.mean(sample_deltas,axis=0)
    groups = [mean_delta[labels==i] for i in range(10)]
    rng = np.random.default_rng(8533000)
    replicates = np.empty(10000)
    for start in range(0,len(replicates),100):
        means = [g[rng.integers(len(g),size=(100,len(g)))].sum(1) for g in groups]
        replicates[start:start+100] = np.sum(means,axis=0)*100/len(labels)
    write("redes.json",dict(selection_sha256=sha256((OUT/"seleccion.json").read_bytes()).hexdigest(),
                            rows=rows, selected=DOSES[best],delta=100*float(mean_delta.mean()),
                            ci=np.quantile(replicates,[.025,.975]).tolist(),n=len(labels)))
    print("Tres checkpoints y 54 evaluaciones verificadas; dosis elegida",DOSES[best],flush=True)


if __name__=="__main__":
    main()
