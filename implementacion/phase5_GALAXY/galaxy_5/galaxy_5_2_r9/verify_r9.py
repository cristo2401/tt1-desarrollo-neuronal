"""Rebuild committed models and independent count/interval checks from immutable traces."""
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch

import arena
import campaign_r8 as old
from arena_r9 import ART,ROOT,CAPS,EVAL_IDS,REGIMES,PUBLIC,banks_for,encounters,make,plan,panels,rng
from controller import decision,frame
from live_r8 import readers_group,predict
from neurodev_galaxy2.durability import load_json,save_json
from organism import Organism,Action,fit_visit
from policy_r8 import choose
from replicate_r9 import TYPES,stream_for
from run_r9 import components,arms,tag
from scenes import scenes
from stats_r8 import ci
from streams import ancestry,stream_hash
from verify_r8 import direct

AN=ROOT/"analysis"


def check_states(track,stream):
    m=Organism(track["cap"],track["kind"])
    assert len(stream)==len(track["stages"])==12
    for t,(e,s) in enumerate(zip(stream,track["stages"],strict=True)):
        a=Action(**s["action"])
        assert a in m.actions() and e.task==s["task"]
        m.apply(a,e.task,t)
        fit_visit(m,e,steps=1)
        assert m.snapshot()==s["one"]
        fit_visit(m,e,first=1)
        assert m.snapshot()==s["post"]
        m.check()


def lineage(rid):
    parts=components()
    choice=load_json(ART/"choice.json")
    bank=banks_for(rid,(*PUBLIC,"outside"))
    primary=[]
    checks=actions=rep_actions=counts=0
    for reg in REGIMES:
        for o in range(2):
            st=encounters(rid,o,"EVAL",0,reg,bank)
            digest=stream_hash(st)
            outside=panels(rid,o,"EVAL",0,reg,bank["outside"],"outside",512)
            for cap in CAPS:
                file=tag(rid,reg,o,cap)
                tr=load_json(ART/"decisions"/file)
                sc=load_json(ART/"scores"/file)
                assert tr["stream"]==sc["stream"]==digest
                vals={}
                for name,track in tr["arms"].items():
                    check_states(track,st)
                    actions+=len(st)
                    m=Organism(cap,track["kind"])
                    transfers=[]
                    for t,(s,grow,e) in enumerate(zip(track["stages"],sc["arms"][name]["rows"],st,strict=True)):
                        a=Action(**s["action"])
                        if o==0 and cap==2 and reg=="iid":
                            if track["method"]=="r8_four":
                                expected,_=choose(m,e,t,"trees",{"trees":parts[0]},quota=4)
                            else:
                                fr=frame(m,e,t,parts[0])
                                expected=fr.actions[decision(fr,track["method"],track["threshold"],parts[1],parts[2])]
                            assert a==expected
                            checks+=1
                        m.apply(a,e.task,t)
                        x,y=outside[e.task]
                        pre=np.mean((direct(m.snapshot(),e.task,x)>0)==(y>0))
                        assert pre==grow["pre"]
                        if grow["alias"]:
                            transfers.append(pre)
                        for task,v in grow["old"].items():
                            x,y=outside[int(task)]
                            assert int(v*512)==np.count_nonzero((direct(s["post"],int(task),x)>0)==(y>0))
                            counts+=1
                        counts+=1
                        m=Organism.restore(s["post"])
                    vals[name]=np.mean(transfers)
                if reg=="iid":
                    primary.append([vals[choice["metric"]]-vals[n] for n in ("r8_menu",choice["simple"])])
    banks=banks_for(rid,("rep_current","rep_support","rep_extra"))
    for reg in TYPES:
        for o in range(2):
            st=stream_for(rid,o,reg,banks)
            for cap in CAPS:
                tr=load_json(AN/"replication"/"decisions"/tag(rid,reg,o,cap))
                assert stream_hash(st)==tr["stream"]
                for track in tr["arms"].values():
                    check_states(track,st)
                    rep_actions+=len(st)
    return dict(rid=rid,actions=actions,rep_actions=rep_actions,selection_checks=checks,counts=counts,
                deltas=np.mean(primary,axis=0).tolist())


@torch.inference_mode()
def raw_audit():
    lib,selected=ancestry()
    device=load_json(ART/"environment.json")["device"]
    method=load_json(ART/"choice.json")["metric"]
    result=[]
    for group in range(6):
        ids,readers=readers_group(group,lib,selected,device)
        for rid,reader in zip(ids,readers,strict=True):
            raw={"G":scenes(rid,"R9_outside","joint",2,128)[:2],"S":arena.episodes(rid,"R9_outside","SET",2,512)}
            cache=banks_for(rid,("outside",))["outside"]
            snapshot=load_json(ART/"decisions"/tag(rid,"iid",0,2))["arms"][method]["stages"][-1]["post"]
            m=Organism.restore(snapshot)
            _,specs,_=plan(rid,0,"EVAL",0,"iid")
            err=0.
            differences=0
            for task,(domain,rule) in specs.items():
                gen=rng("raw validation",rid,task)
                x,_=make(cache,(domain,rule),128,rng("raw validation",rid,task))
                patterns=gen.permutation(np.tile(np.arange(8),16))
                raw_calls=[]
                for j,k in enumerate(("G","S","G") if domain=="M" else (domain,)*3):
                    xx,y=raw[k]
                    positions=np.stack([np.flatnonzero(y.numpy()==v) for v in range(2)])
                    ix=positions[(patterns>>j)&1,gen.integers(positions.shape[1],size=len(patterns))]
                    raw_calls.append((k,xx[ix].to(device)))
                z=predict(reader,m,task,raw_calls).cpu().numpy()
                ref=direct(snapshot,task,x)
                differences+=int(np.count_nonzero((z>0)!=(ref>0)))
                err=max(err,float(np.max(np.abs(z-ref))))
            assert err<.001 and differences==0,(rid,err,differences)
            result.append(dict(rid=rid,decisions=128*6,maximum_error=err,disagreements=differences))
    return result


def check_api():
    from adn_r9 import DevelopmentController
    rid=EVAL_IDS[0]
    stream=encounters(rid,0,"EVAL",0,"iid",banks_for(rid,PUBLIC))
    records=load_json(ART/"decisions"/tag(rid,"iid",0,2))["arms"]
    checks=0
    for method in ("direct","proto","margin","contrast","joint","arrival","raw","delayed","r8_menu"):
        policy=DevelopmentController.load(method)
        m=Organism(2,"dynamic")
        for t,(e,s) in enumerate(zip(stream,records[method]["stages"],strict=True)):
            assert policy.propose(m,t,e.task,e.support,e.memory)==Action(**s["action"])
            m=Organism.restore(s["post"])
            checks+=1
    return checks


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    for path in (ART/"protocol.json",ART/"fit_seal.json",ART/"controller_seal.json",ART/"decisions_seal.json",ART/"complete.json",
        AN/"ambiguity"/"complete.json",AN/"replication"/"complete.json",AN/"replication"/"decisions_seal.json"):
        old.verify(load_json(path)["files"])
    when=lambda file:file.stat().st_mtime_ns
    assert when(ART/"controller_seal.json")<=min(map(when,(ART/"decisions").glob("*.json")))
    for lock,public in ((ART/"decisions_seal.json","outside"),(AN/"replication"/"decisions_seal.json","rep_test")):
        assert when(lock)<=min(map(when,(ART/"sensors"/public).glob("*.json")))
    with ProcessPoolExecutor(max_workers=8,mp_context=mp.get_context("spawn")) as pool:
        records=list(pool.map(lineage,EVAL_IDS))
    z=load_json(ART/"summary.json")
    for i,name in enumerate(("r8_menu",z["simple"])):
        measured=ci([r["deltas"][i] for r in records])
        expected=z["results"]["iid"]["contrasts"][z["metric"]+"-"+name]["transfer"]
        np.testing.assert_allclose([measured["mean"],*measured["ci"]],[expected["mean"],*expected["ci"]],atol=1e-13,rtol=0)
    raw=raw_audit()
    out=dict(records=records,raw=raw,public_api_checks=check_api(),primary_commits=sum(r["actions"] for r in records),
             replica_commits=sum(r["rep_actions"] for r in records),decisions_reselected=sum(r["selection_checks"] for r in records),
             score_counts=sum(r["counts"] for r in records),raw_decisions=sum(r["decisions"] for r in raw))
    save_json(AN/"verification.json",out)
    old.seal(AN/"verification_seal.json",[AN/"verification.json",ROOT/"verify_r9.py",ROOT/"adn_r9.py",ART/"complete.json",
                                         AN/"ambiguity/complete.json",AN/"replication/complete.json"])
    print({k:v for k,v in out.items() if k not in ("raw","records")})


if __name__=="__main__":
    main()
