"""Disjoint reader IDs and new judge IDs for the eight-byte follow-up."""
from pathlib import Path

import numpy as np
import torch

from base61 import OUT, PANELS, ROOT, rng, unit
from campaign_r8 import seal
from cohort61 import new_life
from common53 import check
from neurodev_galaxy2.durability import load_json, save_checkpoint, worker_lock
from readers61 import fit_model, pointer, splits
from run60 import parallel
from sensors53 import dataset, DOMAINS, NATIVE, summaries
from train_r12 import configure

R = OUT / "refinement"
IDS = range(1000,1024)
JOBS = [(p,i) for i in IDS for p in PANELS]


def partition(k, labels, original):
    primary = splits(k,labels,original)
    groups = {s:[] for s in ("fit","judge_principal","judge_replica")}
    for c in range(len(NATIVE[k])):
        pool = primary["fit"][labels[primary["fit"]] == c]
        pool = rng("followup split",k,c).permutation(pool)
        n = max(1,len(pool)//6)
        for name,ix in (("judge_principal",pool[:n]),("judge_replica",pool[n:2*n]),("fit",pool[2*n:])):
            groups[name].extend(ix)
    for p in PANELS:
        for role in ("experience","recovery"):
            groups[role+"_"+p] = primary[role+"_"+p]
    groups = {key:np.sort(v).astype(np.int64) for key,v in groups.items()}
    ids = np.concatenate(list(groups.values()))
    assert len(set(ids)) == len(ids)
    assert not set(ids) & (set(primary["judge_principal"])|set(primary["judge_replica"]))
    return groups


def encode(private):
    roles = ("judge",) if private else ("experience","recovery")
    end = R / ("judge_readers.json" if private else "public_readers.json")
    with worker_lock(R/".sensors.lock"):
        source = R/"reader_design.json"
        seal(source,[ROOT/"REFINAMIENTO.md",ROOT/"refine_data61.py",OUT/"analysis_seal.json",OUT/"sensors/design.json"])
        targets = [source]
        if private:
            check(R/"trajectories_seal.json")
            targets += [R/"trajectories_seal.json",R/"public_readers.json"]
        if end.exists():
            check(end)
            return
        device = torch.device(configure())
        for k,domain in enumerate(DOMAINS):
            x,y,original = dataset(k)
            groups = partition(k,y,original)
            fit = groups["fit"]
            train = None if private else x[fit].to(device)
            for p in PANELS:
                idx = {r:groups[r+"_"+p] for r in roles}
                tensors = {r:x[ix].to(device) for r,ix in idx.items()}
                for i in IDS:
                    weight = pointer("weights",p,i,k)
                    paths = {r:pointer(r,p,i,k) for r in roles}
                    if private and not weight.exists():
                        raise ValueError("Missing fitted reader")
                    if not all(v.exists() for v in paths.values()):
                        model = fit_model(train,y[fit],p,i,k,device)
                        for role,path in paths.items():
                            if not path.exists():
                                ix = idx[role]
                                save_checkpoint(path,{"prob":summaries(model,tensors[role]),"ids":torch.tensor(ix),
                                    "y":torch.tensor(y[ix]),"reader":f"{p}/{i}/{k}","role":role})
                    for path in (weight,*paths.values()):
                        targets.extend((path,path.parent/load_json(path)["blob"]))
            print("Lectores de refinamiento",roles,domain,flush=True)
        seal(end,targets)


def cohorts():
    check(R/"public_readers.json")
    end = R/"cohorts.json"
    if not end.exists():
        parallel(new_life,JOBS,10)
        seal(end,[R/"public_readers.json",OUT/"cohort_design.json",
                  *(unit(g,p,i) for p,i in JOBS for g in ("cohorts","students","vault"))])
    check(end)


if __name__ == "__main__":
    import sys
    encode("--private" in sys.argv)
    if "--private" not in sys.argv:
        cohorts()
