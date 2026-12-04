"""Rebuild commits, independently read sparse states, and replay the raw perceptual path."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import numpy as np
import torch

import arena
import campaign_r8 as c
from live_r8 import predict,readers_group
from neurodev_galaxy2.durability import load_json,save_json
from organism import Action,Organism,fit_visit
from scenes import scenes
from stats_r8 import ci
from streams import (ART,BUDGETS,ROOT,EVAL_IDS,ancestry,compose,encounters,load_banks,panels,rng,
                     stream_hash,task_plan)

AN=ROOT/"analysis"


def direct(snapshot,task,x,allow_cold=True):
    weights=np.array(snapshot["common"])
    branch=snapshot["routes"].get(str(task))
    key=str(branch)
    if key in snapshot["live"]:
        weights+=snapshot["live"][key]
    elif allow_cold and key in snapshot["cold"]:
        weights+=np.frombuffer(bytes.fromhex(snapshot["cold"][key]),dtype=np.float64)
    return x[:,1]+np.einsum("ij,j->i",x,weights,optimize=False)


def audit_individual(rid):
    banks=load_banks(rid,(*c.PUBLIC,"outside"))
    external=0
    commits=0
    primary=[]
    voluntary=Counter()
    for order in (0,1):
        history=encounters(rid,order,"EVAL",banks)
        stream=stream_hash(history)
        outer=panels(rid,order,"EVAL",banks["outside"],"outside",512)
        for cap in BUDGETS:
            fn=f"{rid}_{order}_{cap}.json"
            tr=load_json(ART/"external_traces"/fn)
            sc=load_json(ART/"scores"/fn)
            assert tr["stream"]==sc["stream"]==stream
            nums={}
            for name,arm in tr["arms"].items():
                m=Organism(cap,arm["stages"][0]["before"]["kind"])
                for t,(e,st,scores) in enumerate(zip(history,arm["stages"],sc["arms"][name]["stages"],strict=True)):
                    assert m.snapshot()==st["before"]
                    a=Action(**st["action"])
                    assert a in m.actions()
                    m.apply(a,e.task,t)
                    assert m.snapshot()==st["ready"]
                    fit_visit(m,e,steps=1)
                    assert m.snapshot()==st["one"]
                    fit_visit(m,e,first=1)
                    assert m.snapshot()==st["post"]
                    m.check()
                    commits+=1
                    if name=="dynamic" and a.op=="reuse" and a.victim>=0:
                        voluntary[(cap,a.remove)]+=1
                    for hot,field in ((True,"scores"),(False,"live_only")):
                        for key,value in scores[field].items():
                            tag=int(key)
                            x,y=outer[tag]
                            obs=direct(st["post"],tag,x,allow_cold=hot)
                            assert int(np.count_nonzero((obs>0)==(y>0)))==int(value*len(y)),(rid,order,cap,name,t,tag)
                            external+=1
                if cap in (1,2) and name in ("dynamic","fixed"):
                    last=history[-1].task
                    recording=arm["stages"][-1]["post"]
                    keep=[]
                    for task,(x,y) in outer.items():
                        if task!=last:
                            keep.append(np.mean((direct(recording,task,x)>0)==(y>0)))
                    nums[name]=float(np.mean(keep))
                    assert nums[name]==sc["arms"][name]["metrics"]["retention"]
                assert arm["recovery"]["0"]["sham"]==arm["stages"][-1]["post"]
            if nums:
                primary.append(nums["dynamic"]-nums["fixed"])
    return dict(rid=rid,commits=commits,prediction_counts=external,primary=np.mean(primary).item(),
                voluntary={f"{k[0]}_{k[1]}":v for k,v in voluntary.items()})


@torch.inference_mode()
def raw_check():
    lib,selected=ancestry()
    device=load_json(ART/"environment.json")["device"]
    result=[]
    for g in range(6):
        ids,readers=readers_group(g,lib,selected,device)
        for rid,reader in zip(ids,readers,strict=True):
            banks=load_banks(rid,("outside",))["outside"]
            raw={"G":scenes(rid,"R8_outside","joint",2,128)[:2],"S":arena.episodes(rid,"R8_outside","SET",2,512)}
            max_sensor=0.
            signs=0
            for tag,(x,y) in raw.items():
                scores=torch.cat([reader(tag,v.to(device)).cpu() for v in x.split(128)])
                independent=torch.stack([scores[y==bit] for bit in (0,1)])
                ref=torch.from_numpy(banks[tag])
                max_sensor=max(max_sensor,float((independent-ref).abs().max()))
                signs+=int(((independent>0)!=(ref>0)).sum())
            trace=load_json(ART/"external_traces"/f"{rid}_0_2.json")
            snapshot=trace["arms"]["dynamic"]["stages"][-1]["post"]
            model=Organism.restore(snapshot)
            _,specs,_=task_plan(rid,0,"EVAL")
            n=128
            max_output=0.
            disagreements=0
            for task,(layout,rule) in specs.items():
                gen=rng(rid,0,"raw check",task)
                x,y=compose(banks,(layout,rule),n,rng(rid,0,"raw check",task))
                patterns=gen.permutation(np.tile(np.arange(8),n//8))
                calls=[]
                for j,source in enumerate(("G","S","G") if layout=="M" else (layout,)*3):
                    raw_x,raw_y=raw[source]
                    positions=np.stack([np.flatnonzero(raw_y.numpy()==bit) for bit in range(2)])
                    idx=positions[(patterns>>j)&1,gen.integers(positions.shape[1],size=n)]
                    calls.append((source,raw_x[idx].to(device)))
                z=predict(reader,model,task,calls).cpu().numpy()
                ref=direct(snapshot,task,x)
                err=float(np.max(np.abs(z-ref)))
                max_output=max(max_output,err)
                disagreements+=int(np.count_nonzero((z>0)!=(ref>0)))
            assert max_output<.001 and max_sensor<.001 and disagreements==0 and signs==0,(rid,max_output,max_sensor,disagreements,signs)
            result.append(dict(rid=rid,base_parameters=sum(p.numel() for p in reader.parameters()),
                raw_decisions=n*len(specs),max_margin_difference=max_output,native_margin_difference=max_sensor,
                native_sign_disagreements=signs,decision_disagreements=disagreements))
    return result


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    for f in ("protocol","serialization_seal","controller_seal","decisions_seal","complete"):
        c.verify(load_json(ART/f"{f}.json")["files"])
    moment=lambda path:path.stat().st_mtime_ns
    assert moment(ART/"controller_seal.json")<=min(map(moment,(ART/"external_traces").glob("*.json")))
    assert moment(ART/"decisions_seal.json")<=min(map(moment,(ART/"sensors"/"outside").glob("*.json")))
    assert moment(ART/"decisions_seal.json")<=min(map(moment,(ART/"scores").glob("*.json")))
    with ProcessPoolExecutor(max_workers=8,mp_context=mp.get_context("spawn")) as pool:
        records=list(pool.map(audit_individual,EVAL_IDS))
    actual=ci([r["primary"] for r in records])
    primary=load_json(ART/"summary.json")["budgets"]["tight"]["contrasts"]["dynamic-fixed"]["retention"]
    np.testing.assert_allclose([actual["mean"],*actual["ci"]],[primary["mean"],*primary["ci"]],rtol=0,atol=1e-14)
    raw=raw_check()
    out=dict(records=records,raw=raw,replayed=sum(r["commits"] for r in records),checked=sum(r["prediction_counts"] for r in records),
             raw_decisions=sum(r["raw_decisions"] for r in raw),primary=actual)
    save_json(AN/"verification.json",out)
    c.seal(AN/"verification_seal.json",[AN/"verification.json",ROOT/"live_r8.py",ROOT/"verify_r8.py",ART/"complete.json"])
    print(out["replayed"],"decisiones repetidas;",out["checked"],"conteos comprobados;",out["raw_decisions"],"inferencias crudas")


if __name__=="__main__":
    main()
