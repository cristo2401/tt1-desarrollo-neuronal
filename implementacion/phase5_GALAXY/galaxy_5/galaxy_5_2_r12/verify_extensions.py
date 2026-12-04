"""Independent readout of the two supplemental studies from sealed phenotype checkpoints and payoffs."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import numpy as np

import factorial_r12 as fact
import followup_r12 as follow
from campaign_r8 import seal
from development import Plan, menu
from experiment import verify
from neurodev_galaxy2.durability import load_json, save_json
from organism import Organism
from policy_r12 import DevelopmentController
from report_r12 import stem
from stats_r8 import ci
from train_r12 import WORKERS
from twins_r12 import fork
from verify_r8 import direct
from world_r12 import ART,EVAL_IDS,PUBLIC,ROOT,design,judge_for


def acc(snapshot,k,judge):
    x,y = judge[k]
    return float(np.count_nonzero((direct(snapshot,k,x)>0)==(y>0))/len(y))


def check_follow(rid):
    bank = follow.fresh_banks(rid,("judge",))
    results,counts = {},dict(landmarks=0,changed=0,paths=0,shared_receipts=0)
    source = load_json(follow.OUT/"scores"/(rid+".json"))["rows"]
    for order in (0,1):
        judge = judge_for(rid,order,"EVAL","main",bank,"judge",follow.REPETITION)
        _,_,ids = design(rid,order,"EVAL","main",follow.REPETITION)
        for cap in (1,2):
            data = load_json(follow.OUT/"decisions"/stem(rid,"new",order,cap))
            original = data["original"]
            counts["landmarks"]+=8
            for f in data["changed"]:
                t = f["visit"]
                counts["changed"]+=1
                ends = {}
                for head in follow.TAGS:
                    for onward in follow.TAGS:
                        track = original if head==onward=="long" else original[:t]+f["paths"][head+"_"+onward]
                        counts["paths"]+=1
                        assert len(track)==12 and all((a["indices"],a["labels"])==(b["indices"],b["labels"]) for a,b in zip(track,original,strict=True))
                        counts["shared_receipts"]+=len(track)*8
                        seen,rules = set(),set()
                        arrivals,early,learned = [],[],[]
                        m = Organism(cap,"dynamic")
                        for i,stage in enumerate(track):
                            tag = stage["task"]
                            m.apply(Plan.unpack(stage["plan"]).action,tag,i)
                            now = acc(m.snapshot(),tag,judge)
                            after4 = acc(stage["fourth"],tag,judge)
                            after12 = acc(stage["post"],tag,judge)
                            if tag not in seen:
                                early.append(after4)
                                learned.append(after12)
                                if ids[tag] in rules:
                                    arrivals.append(now)
                            seen.add(tag)
                            rules.add(ids[tag])
                            if i==t:
                                anchors = set(seen)
                                earlier = seen-{tag}
                                previous = np.mean([acc(stage["post"],k,judge) for k in earlier]) if earlier else after12
                                partial = .25*now+.10*(after4+after12)+.25*previous-.015*(stage["plan"]["action"]["op"]=="grow")
                            m = Organism.restore(stage["post"])
                        ret = np.mean([acc(track[-1]["post"],k,judge) for k in seen-{tag}])
                        cost = np.mean([s["plan"]["action"]["op"]=="grow" for s in track])
                        vals = {k:np.mean([acc(track[i]["post"],a,judge) for a in anchors]) for k,i in
                                (("anchors_2",t+2),("anchors_4",t+4),("anchors_end",11))}
                        vals.update(U2=partial+.30*vals["anchors_2"],Uend=partial+.30*vals["anchors_end"],
                                    J=.3*np.mean(arrivals)+.35*ret+.2*np.mean(early)+.15*np.mean(learned)-.015*cost)
                        ends[head,onward] = vals
                for onward in follow.TAGS:
                    actual = {k:x-ends["r11",onward][k] for k,x in ends["long",onward].items()}
                    expected, = [r["delta"] for r in source if (r["order"],r["cap"],r["visit"],r["follow"])==(order,cap,t,onward)]
                    for k in actual:
                        np.testing.assert_allclose(actual[k],expected[k],atol=1e-13,rtol=0)
                        results[onward,k] = results.get((onward,k),0.)+actual[k]/32
    assert 2*counts["changed"]==len(source)
    return counts,results


def check_fact(rid):
    pre = load_json(fact.OUT/"decisions"/(rid+".json"))["rows"]
    rows = load_json(fact.OUT/"scores"/(rid+".json"))["rows"]
    bank = fact.load_banks(rid,(*fact.ROLES,"judge"))
    ctl = DevelopmentController.load()
    replayed = 0
    groups = {}
    for rep in range(fact.CASES):
        subset = [r for r in rows if r["rep"]==rep]
        assert len(subset)==4 and all(r["indices"]==subset[0]["indices"] and r["labels"]==subset[0]["labels"] for r in subset)
    for before,r in zip(pre,rows,strict=True):
        assert all(r[k]==v for k,v in before.items())
        plans = [Plan.unpack(p) for p in r["plans"]]
        goals = np.array(r["outcomes"])[:,-1]
        grows = np.array([p.kind=="grow" for p in plans])
        delta = max(goals[grows])-max(goals[~grows])
        assert abs(delta-r["growth_advantage"])<1e-13
        k = f"{r['similarity']}_{r['cap']}"
        groups.setdefault(k,[]).append((float(plans[r["choices"]["long"]].kind=="grow"),delta))
        if r["rep"]==0:
            from arena_r9 import make
            from world_r12 import rng
            tasks,w,env,paid = fact.case(rid,0,r["similarity"],bank)
            m = fact.organism(w,r["cap"])
            assert all(np.array_equal(m.weights(i),v) for i,v in enumerate(w))
            f = menu(ctl.acquisition,m,2,2,env[0].stream.memory,paid[0].presented(env[0].pool_x))
            assert all(f.plans[ctl.choose(f,arm)]==plans[index] for arm,index in r["choices"].items())
            judge = {i:make(bank["F_judge"],v,512,rng("factorial judge",rid,0,i)) for i,v in tasks.items()}
            for i,p in enumerate(plans):
                np.testing.assert_allclose(fork(ctl.acquisition,m,p,2,env,paid,judge,start=2),r["outcomes"][i],rtol=0,atol=1e-13)
                replayed += 1
    return {k:np.mean(v,axis=0) for k,v in groups.items()},replayed


def reader(rid):
    counts,following = check_follow(rid)
    factorial,twin_count = check_fact(rid)
    return counts,following,factorial,twin_count


def equal_ci(values,reported):
    z = ci(values)
    np.testing.assert_allclose([z["mean"],*z["ci"]],[reported["mean"],*reported["ci"]],rtol=0,atol=1e-13)


def main():
    for place in (follow.OUT,fact.OUT):
        verify(load_json(place/"complete.json")["files"])
        assert (place/"decision_seal.json").stat().st_mtime_ns<=min(p.stat().st_mtime_ns for p in (place/"sensors"/"judge").glob("*.json"))
    with ProcessPoolExecutor(max_workers=WORKERS,mp_context=mp.get_context("spawn")) as pool:
        records = list(pool.map(reader,EVAL_IDS))
    fs = load_json(follow.OUT/"summary.json")
    for tag,metrics in fs["effects"].items():
        for k,target in metrics.items():
            equal_ci([r[1].get((tag,k),0.) for r in records],target)
    fx = load_json(fact.OUT/"summary.json")
    for k,row in fx["table"].items():
        for i,label in enumerate(("grow","growth_advantage")):
            equal_ci([r[2][k][i] for r in records],row[label])
    for k,metrics in fx["contrasts"].items():
        a,b = k.split("-")
        for i,label in enumerate(("grow","growth_advantage")):
            equal_ci([r[2][a][i]-r[2][b][i] for r in records],metrics[label])
    counts = {k:sum(r[0][k] for r in records) for k in records[0][0]}
    assert (counts["changed"],counts["landmarks"])==(fs["changed"],fs["states"])
    path = ROOT/"analysis"/"extension_verification.json"
    save_json(path,dict(follow=counts,factorial_conditions=fx["states"],direct_factorial_twins=sum(r[3] for r in records)))
    seal(ROOT/"analysis"/"extension_verification_seal.json",[path,ROOT/"verify_extensions.py",fact.OUT/"complete.json",follow.OUT/"complete.json"])
    print("Dos extensiones verificadas.",counts,flush=True)


if __name__=="__main__":
    main()
