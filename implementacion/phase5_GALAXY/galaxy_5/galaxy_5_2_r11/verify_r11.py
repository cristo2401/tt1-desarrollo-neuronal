"""Reconstruct committed states, independently count scores and check true early exits."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import numpy as np
import torch

from active_r10 import LabelOracle, Support
from arena_r10 import draw_pool
from arena_r11 import ART, CAPACITIES, LABEL_COST, LEVELS, REGIMES, ROOT, banks_for, cohort, design, environment, fresh_scenes, outside, rng, roles
from campaign_r8 import seal
from experiment import verify
from learn_r11 import CORE
from live_r8 import readers_group
from neurodev_galaxy2.durability import load_json, save_json
from organism import Action, Organism, fit_visit
from report_r11 import filename
from run_r10 import fingerprint
from stats_r8 import ci
from stop_r11 import ARMS, StoppingController
from streams import EVAL_IDS, ancestry
from triads_r11 import METHODS as TRIO_METHODS, MODES, ROLES as TRIO_ROLES, trio
from verify_r8 import direct


def audited_choice(controller,model,t,event,arm,spent):
    if arm=="yoked":
        method,query = f"fixed{spent}","learned"
    elif arm in ("coverage8","coverage16","adaptive_coverage"):
        method = controller.config["candidate"] if arm=="adaptive_coverage" else "fixed"+arm[8:]
        query = "coverage"
    else:
        method,query = arm,"learned"
    oracle = LabelOracle(event.pool_y)
    def bounded(ix):
        if len(oracle.ordered)+len(ix)>spent:
            raise AssertionError("the policy tried to inspect the unrevealed suffix")
        return oracle.request(ix)
    e = event.stream
    result = controller.propose(model,t,e.task,e.memory,event.pool_x,bounded,method,query=query)
    assert oracle.ordered==result.indices
    return result


def check_reader(rid):
    controller = StoppingController.load()
    candidate,best_fixed = controller.config["candidate"],controller.config["best_fixed"]
    banks = banks_for(rid,roles("AB",(*CORE,"judge","advisor")))
    totals = dict(actions=0,labels=0,score_counts=0,full_equivalence=0,live_replays=0,paired_spend_checks=0)
    stats = {}
    for reg in REGIMES:
        all_stats = []
        for o in (0,1):
            env = environment(rid,o,"EVAL",reg,banks)
            judge = outside(rid,o,"EVAL",reg,banks,"judge")
            advisor = outside(rid,o,"EVAL",reg,banks,"advisor",256)
            origins = design(rid,o,"EVAL",reg)[2]
            for cap in CAPACITIES:
                name = filename(rid,reg,o,cap)
                seal_record = load_json(ART/"decisions"/name)
                yoke = load_json(ART/"yoked"/name)
                score = load_json(ART/"scores"/name)
                assert fingerprint(env)==score["stream"]==seal_record["stream"]==yoke["stream"]
                other = load_json(ART/"decisions"/filename(rid,reg,1-o,cap))["arms"][candidate]["stages"]
                shuffled = rng("yoked",rid,reg,o,cap).permutation([len(s["indices"]) for s in other]).tolist()
                assert yoke["from_order"]==1-o and yoke["budgets"]==shuffled
                assert shuffled==[len(s["indices"]) for s in yoke["track"]["stages"]]
                totals["paired_spend_checks"]+=1
                variates = {}
                for arm in ARMS:
                    tr = yoke["track"] if arm=="yoked" else seal_record["arms"][arm]
                    measured = score["arms"][arm]["rows"]
                    m = Organism(cap,"dynamic")
                    seen,functions=set(),set()
                    transfer,acq,spend,growth = [],[],[],[]
                    for t,(stage,row,event) in enumerate(zip(tr["stages"],measured,env,strict=True)):
                        task = stage["task"]
                        e = event.stream
                        indices,labels = stage["indices"],stage["labels"]
                        n = len(indices)
                        assert e.task==task and n in LEVELS and len(set(indices))==n and indices[:4]==list(range(4))
                        assert min(indices)>=0 and max(indices)<64 and np.array_equal(event.pool_y[indices],labels)
                        assert stage["trace"][-1]["stop"] and stage["trace"][-1]["n"]==n
                        assert not any(s["stop"] for s in stage["trace"][:-1]) and stage["previews"]==4*len(stage["trace"])
                        action = Action(**stage["action"])
                        assert action in m.actions()
                        if n==16:
                            support = Support(indices,labels).presented(event.pool_x)
                            assert controller.acquisition.final.propose(m,t,task,support,e.memory)==action
                            totals["full_equivalence"]+=1
                        if reg=="main" and cap==2 and o==0:
                            replay = audited_choice(controller,m,t,event,arm,n)
                            assert replay.indices==indices and replay.action==action and replay.trace==stage["trace"]
                            totals["live_replays"]+=1
                        x,y = judge[task]
                        option = None
                        if m.touched:
                            ax,ay = advisor[task]
                            sources = sorted(m.touched)
                            w = [m.common+m.weights(s) for s in sources]
                            best = max(range(len(w)),key=lambda j:np.mean((ax[:,1]+ax@w[j]>0)==(ay>0)))
                            option = float(np.mean((x[:,1]+x@w[best]>0)==(y>0)))
                        assert row["available_before"]==option
                        avoid = option is not None and option>=.90 and action.op=="grow"
                        assert avoid==row["avoidable_growth"]
                        growth.append(avoid)
                        m.apply(action,task,t)
                        pre = float(np.mean((direct(m.snapshot(),task,x)>0)==(y>0)))
                        assert pre==row["pre"]
                        first = task not in seen
                        alias = first and origins[task] in functions
                        assert (first,alias)==(row["first"],row["alias"])
                        if alias:
                            transfer.append(pre)
                        seen.add(task)
                        functions.add(origins[task])
                        fit_visit(m,e)
                        m.check()
                        assert m.snapshot()==stage["post"]
                        oldscores = {}
                        for tag in seen:
                            x,y = judge[tag]
                            count = int(np.count_nonzero((direct(stage["post"],tag,x)>0)==(y>0)))
                            assert count==int(row["old"][str(tag)]*len(y))
                            oldscores[tag] = count/len(y)
                        if first:
                            acq.append(oldscores[task])
                        spend.append(n)
                        totals["actions"]+=1
                        totals["labels"]+=n
                        totals["score_counts"]+=1+len(seen)
                    retention = np.mean([v for tag,v in oldscores.items() if tag!=task])
                    q = .5*np.mean(transfer)+.4*retention+.1*np.mean(acq)
                    variates[arm] = dict(labels=np.mean(spend),savings=(16-np.mean(spend))/16,transfer=np.mean(transfer),
                                         retention=retention,acquire=np.mean(acq),avoidable=np.mean(growth),net=q-LABEL_COST*np.mean(spend))
                    for k,v in variates[arm].items():
                        np.testing.assert_allclose(score["arms"][arm]["metrics"][k],v,rtol=0,atol=1e-13)
                all_stats.append(variates)
        stats[reg] = {ref:{key:float(np.mean([s[candidate][key]-s[ref][key] for s in all_stats]))
                      for key in ("labels","savings","transfer","retention","acquire","avoidable","net")}
                      for ref in {"fixed16",best_fixed,"yoked"}}
    return dict(reader=rid,counts=totals,contrasts=stats)


def verify_triads(controller):
    expected = load_json(ART/"summary.json")["three_branches"]
    recalc = {k:{m:[] for m in TRIO_METHODS} for k in MODES}
    comparisons = histories = 0
    for rid in EVAL_IDS:
        rec = load_json(ART/"triads"/(rid+".json"))["rows"]
        model,memory,rules,(left,_),_,gen = trio(banks_for(rid,TRIO_ROLES),rid,0)
        pool_bank = banks_for(rid,["trio_pool"])["trio_pool"]
        for mode in MODES:
            x,cells = draw_pool(pool_bank,"M",gen,mode,left)
            records = [r for r in rec if r["mode"]==mode]
            example = next(r for r in records if r["rep"]==0)
            for m in TRIO_METHODS:
                a = np.array([r["arms"][m]["choices"] for r in records])
                n = np.array([r["arms"][m]["costs"] for r in records])
                assert np.isin(n,LEVELS).all()
                matches = a==np.array([0,1,2,-1])
                recalc[mode][m].append([matches.all(1).mean(),matches[:,3].mean(),n.mean()])
                comparisons += matches.size
                for j,rule in enumerate(rules):
                    budget = example["arms"][m]["costs"][j]
                    def request(ix):
                        assert len(oracle.ordered)+len(ix)<=budget
                        return oracle.request(ix)
                    oracle = LabelOracle(2*rule[cells]-1)
                    actual = controller.propose(model,3,3,memory,x,request,m)
                    value = -1 if actual.action.op=="grow" else actual.action.source
                    assert actual.indices==example["arms"][m]["indices"][j] and value==example["arms"][m]["choices"][j]
                    histories += 1
    for mode,methods in recalc.items():
        for m,v in methods.items():
            for i,k in enumerate(("joint","novel","labels")):
                estimate = ci(np.asarray(v)[:,i])
                target = expected[mode]["table"][m][k]
                np.testing.assert_allclose([estimate["mean"],*estimate["ci"]],[target["mean"],*target["ci"]],rtol=0,atol=1e-13)
    return dict(scored_requests=comparisons,live_replays=histories)


@torch.inference_mode()
def raw_audit(controller):
    library,choices = ancestry()
    device = load_json(ART/"environment.json")["device"]
    result = []
    for group in range(6):
        ids,readers = readers_group(group,library,choices,device)
        for rid,reader in zip(ids,readers,strict=True):
            for reg in ("main","replica"):
                g = cohort(reg)
                banks = banks_for(rid,roles(g,(*CORE,"judge")))
                raw = dict(banks)
                max_err = 0.
                for role in roles(g,("pool","judge")):
                    raw[role] = {}
                    for family,(x,y) in fresh_scenes(rid,role).items():
                        z = reader(family,x.to(device)).cpu().numpy()
                        raw[role][family] = np.stack([z[y.numpy()==b] for b in (0,1)])
                        max_err = max(max_err,float(abs(raw[role][family]-banks[role][family]).max()))
                assert max_err<.001
                env = environment(rid,0,"EVAL",reg,raw)
                record = load_json(ART/"decisions"/filename(rid,reg,0,2))["arms"][controller.config["candidate"]]["stages"]
                model = Organism(2,"dynamic")
                budgets = actions = indices = flips = 0
                for t,(v,s) in enumerate(zip(env,record,strict=True)):
                    e = v.stream
                    choice = controller.propose(model,t,e.task,e.memory,v.pool_x,LabelOracle(v.pool_y).request)
                    budgets += int(len(choice.indices)!=len(s["indices"]))
                    indices += int(choice.indices!=s["indices"])
                    actions += int(choice.action!=Action(**s["action"]))
                    model = Organism.restore(s["post"])
                test = outside(rid,0,"EVAL",reg,raw,"judge")
                cached = outside(rid,0,"EVAL",reg,banks,"judge")
                for k,(x,y) in test.items():
                    cx,cy = cached[k]
                    assert np.array_equal(y,cy)
                    flips += int(np.count_nonzero((model.predict(k,x)>0)!=(direct(model.snapshot(),k,cx)>0)))
                result.append(dict(reader=rid,panel=reg,max_error=max_err,queries=12,different_indices=indices,
                              different_budgets=budgets,different_actions=actions,classes=6*512,different_classes=flips))
    return result


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for k in ("protocol","fit_seal","selection_seal","decisions_seal","complete"):
        verify(load_json(ART/(k+".json"))["files"])
    assert (ART/"selection_seal.json").stat().st_mtime_ns<=min(p.stat().st_mtime_ns for p in (ART/"decisions").glob("*.json"))
    for g in "AB":
        assert (ART/"decisions_seal.json").stat().st_mtime_ns<=min(p.stat().st_mtime_ns for p in (ART/"sensors"/(g+"_judge")).glob("*.json"))
    with ProcessPoolExecutor(max_workers=8,mp_context=mp.get_context("spawn")) as pool:
        records = list(pool.map(check_reader,EVAL_IDS))
    policy = StoppingController.load()
    reports = load_json(ART/"summary.json")["campaign"]["panels"]
    for reg in REGIMES:
        for ref,measure in records[0]["contrasts"][reg].items():
            for k in measure:
                observed = ci([r["contrasts"][reg][ref][k] for r in records])
                expected = reports[reg]["contrasts"][policy.config["candidate"]+"-"+ref][k]
                np.testing.assert_allclose([observed["mean"],*observed["ci"]],[expected["mean"],*expected["ci"]],rtol=0,atol=1e-13)
    raw = raw_audit(policy)
    trials = verify_triads(policy)
    totals = {k:sum(r["counts"][k] for r in records) for k in records[0]["counts"]}
    raw_counts = {k:sum(r[k] for r in raw) for k in ("queries","different_indices","different_budgets","different_actions","classes","different_classes")}
    path = ROOT/"analysis"/"verification.json"
    save_json(path,dict(counts=totals,raw_counts=raw_counts,raw=raw,triads=trials,lineages=records))
    seal(ROOT/"analysis"/"verification_seal.json",[path,ROOT/"verify_r11.py",ART/"complete.json"])
    print(dict(lifecycle=totals,raw=raw_counts,triads=trials))


if __name__=="__main__":
    main()
