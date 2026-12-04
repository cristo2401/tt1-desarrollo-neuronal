"""Fresh R1 recipient and donor readers, with exams unused anywhere in the first teaching trial."""
import sys
from time import perf_counter, process_time
import numpy as np
import torch
from base62 import OUT, ROOT, PANELS, npz
from campaign_r8 import seal
from common53 import check
from neurodev_galaxy2.durability import load_json, save_json, worker_lock
from refine_data61 import partition as earlier
from sensors53 import DOMAINS, dataset, summaries
from sensors62 import FAMILIES, addr, partition, reader
from train_r12 import configure

R=OUT/"r1"
N=40
P=tuple("r1_"+p for p in PANELS)

def encode(private):
    end=R/("judge_readers.json" if private else "public_readers.json")
    with worker_lock(R/".sensors.lock"):
        if end.exists(): check(end);return
        if private: check(R/"trajectories.json")
        source=R/"reader_design.json"
        seal(source,[ROOT/"POCOS_EJEMPLOS.md",ROOT/"short_sensors62.py",OUT/"results_seal.json",
                     OUT/"sensors/design.json",ROOT/"sensors62.py"])
        req=[source]
        if private: req.extend((R/"public_readers.json",R/"trajectories.json"))
        device=torch.device(configure())
        start,cpu=perf_counter(),process_time()
        counts={}
        for k,d in enumerate(DOMAINS):
            raw,y,original=dataset(k)
            g=partition(k,y,original)
            history=earlier(k,y,original)
            judge=[history["judge_"+p] for p in PANELS]
            old=np.concatenate(list(g.values()))
            assert not np.intersect1d(np.concatenate(judge),old).size and not np.intersect1d(*judge).size
            train=None if private else raw[g["fit"]].to(device)
            counts[d]={}
            for pid,base,ji in zip(P,PANELS,judge,strict=True):
                ids={"judge":ji} if private else {role:g[role+"_"+base] for role in ("experience","lesson")}
                counts[d][pid]={role:len(ix) for role,ix in ids.items()}
                examples={role:raw[ix].to(device) for role,ix in ids.items()}
                for i in range(N):
                    for family in (("alumno",) if private else FAMILIES):
                        w=addr(pid,i,family,k,"weights")
                        paths={s:addr(pid,i,family,k,s) for s in ids}
                        if not all(v.exists() for v in paths.values()):
                            model=reader(train,y[g["fit"]],k,pid,i,family,device,private)
                            for role,path in paths.items():
                                if not path.exists():
                                    ix=ids[role]
                                    npz(path,prob=summaries(model,examples[role]).numpy(),native=y[ix],ids=ix)
                        req.extend([w,w.parent/load_json(w)["blob"],*paths.values()])
            print("R1", "juez" if private else "lectores",d,flush=True)
        if device.type=="cuda": torch.cuda.synchronize()
        cost=end.with_name(end.stem+"_cost.json")
        save_json(cost,dict(wall_s=perf_counter()-start,cpu_s=process_time()-cpu,counts=counts,
                           device=str(device),gpu=torch.cuda.get_device_name() if device.type=="cuda" else None))
        seal(end,[*req,cost])

if __name__=="__main__": encode("--private" in sys.argv)
