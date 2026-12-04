"""New independent family readers; private raw examples are encoded only after trajectories are frozen."""
import argparse
from time import perf_counter, process_time
import numpy as np
import torch
from base62 import OUT, PANELS, PILOT, ROOT, npz, rng
from arena_r9 import features
from campaign_r8 import seal
from common53 import check
from experiment import sha
from neurodev_galaxy2.durability import load_json, save_json, save_checkpoint, load_checkpoint, worker_lock
from readers61 import splits
from refine_data61 import partition as previous_partition
from sensor_entry53 import ReproducibleReader
from sensors53 import DATA, DOMAINS, NATIVE, UPDATES, dataset, summaries
from train_r12 import configure

FAMILIES = ("alumno", "externo")

def partition(k, y, original):
    previous = previous_partition(k, y, original)
    first = splits(k, y, original)
    groups = {s: [] for s in ("fit", "judge_piloto", "judge_principal", "judge_replica")}
    for c in range(len(NATIVE[k])):
        ix = previous["fit"]
        a = rng("raw", k, c).permutation(ix[y[ix] == c])
        h = max(1, len(a)//8)
        for key, block in zip(("judge_piloto", "judge_principal", "judge_replica", "fit"),
                              (a[:h], a[h:2*h], a[2*h:3*h], a[3*h:]), strict=True):
            groups[key].extend(block)
    groups["experience_piloto"] = first["judge_principal"]
    groups["lesson_piloto"] = first["judge_replica"]
    for panel in PANELS:
        groups["experience_" + panel] = previous["experience_" + panel]
        groups["lesson_" + panel] = previous["recovery_" + panel]
    groups = {s: np.sort(a).astype("i8") for s, a in groups.items()}
    ids = np.concatenate(list(groups.values()))
    assert len(np.unique(ids)) == len(ids)
    return groups

def addr(panel, life, family, k, role):
    return OUT / "sensors" / role / f"{panel}_{life:03}_{family}_{k}.{'json' if role == 'weights' else 'npz'}"

def reader(train, y, k, panel, life, family, device, private):
    w = addr(panel, life, family, k, "weights")
    rnd = rng("reader", panel, life, family, k)
    torch.manual_seed(int(rnd.integers(2**31)))
    model = ReproducibleReader(DOMAINS[k], len(NATIVE[k])).to(device)
    if w.exists():
        model.load_state_dict(load_checkpoint(w, device=device)["state"])
        return model.eval()
    if private:
        raise RuntimeError("Missing sealed reader")
    opt = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.01)
    groups = [np.flatnonzero(y==c) for c in range(len(NATIVE[k]))]
    labels = torch.as_tensor(y, device=device)
    for _ in range(UPDATES):
        classes = rnd.integers(len(groups), size=96)
        batch = np.empty(96, dtype=int)
        for c, ix in enumerate(groups):
            mask = classes == c
            batch[mask] = rnd.choice(ix, mask.sum())
        loss = torch.nn.functional.cross_entropy(model(train[batch].float()), labels[batch])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    save_checkpoint(w, {"state":{a:v.detach().cpu() for a,v in model.state_dict().items()},
                        "identity":[panel,life,family,k], "updates":UPDATES})
    return model.eval()

def encode(stage, panels, count, private=False):
    home = OUT / "sensors"
    end = home / f"{stage}_{'judge' if private else 'public'}.json"
    with worker_lock(home/".encode.lock"):
        if end.exists():
            check(end)
            return
        if private:
            check(OUT / f"{stage}_trajectories.json")
        design = home / "design.json"
        seal(design, [ROOT/"sensors62.py",ROOT/"base62.py",ROOT/"SENSORES.md",
                      *(DATA / d / "manifest.json" for d in DOMAINS)])
        targets = [design]
        if private: targets += [OUT/f"{stage}_trajectories.json", home/f"{stage}_public.json"]
        device = torch.device(configure())
        started, cpu = perf_counter(), process_time()
        times, counts = {}, {}
        for k, domain in enumerate(DOMAINS):
            then = perf_counter()
            x, y, original = dataset(k)
            g = partition(k,y,original)
            counts[domain] = {s:len(v) for s,v in g.items()}
            train = None if private else x[g["fit"]].to(device)
            for panel in panels:
                roles = ("judge",) if private else ("experience", "lesson")
                ix = {s:g[s+"_"+panel] for s in roles}
                raw = {s:x[a].to(device) for s,a in ix.items()}
                for i in range(count):
                    for family in (("alumno",) if private else FAMILIES):
                        w = addr(panel,i,family,k,"weights")
                        paths = {s:addr(panel,i,family,k,s) for s in roles}
                        if not all(v.exists() for v in paths.values()):
                            m = reader(train,y[g["fit"]],k,panel,i,family,device,private)
                            for s,path in paths.items():
                                if not path.exists():
                                    npz(path, prob=summaries(m,raw[s]).numpy(), native=y[ix[s]], ids=ix[s])
                        targets += [w,w.parent/load_json(w)["blob"],*paths.values()]
            if device.type == "cuda": torch.cuda.synchronize()
            times[domain] = perf_counter()-then
            print(stage, "juez" if private else "publico", domain, round(times[domain],1), flush=True)
        cost = end.with_name(end.stem+"_cost.json")
        save_json(cost,dict(wall_s=perf_counter()-started,cpu_s=process_time()-cpu,
                           device=str(device), gpu=torch.cuda.get_device_name() if device.type=="cuda" else None,
                           domain_wall_s=times, counts=counts, n=count, panels=list(panels),
                           updates=UPDATES, batch=96))
        seal(end,[*targets,cost])

def bank(panel, life, family, k, role):
    with np.load(addr(panel,life,family,k,role), allow_pickle=False) as f:
        prob, native, ids = f["prob"],f["native"],f["ids"]
    code = 2*((np.arange(prob.shape[1])[:,None] >> np.arange(3)) & 1)-1
    return features(*(prob@code).T), prob, native, ids

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("pilot","confirm"))
    parser.add_argument("--private", action="store_true")
    args=parser.parse_args()
    n=8 if args.stage=="pilot" else load_json(OUT/"choice.json")["n"]
    encode(args.stage,(PILOT,) if args.stage=="pilot" else PANELS,n,args.private)
