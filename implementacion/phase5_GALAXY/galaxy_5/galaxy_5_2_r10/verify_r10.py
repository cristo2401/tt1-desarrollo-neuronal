"""Independent state, acquisition, raw-sensor and interval audit of the sealed campaign."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import numpy as np
import torch

from active_r10 import LabelOracle, METHODS, observed_cells
from arena_r10 import ART, REGIMES, ROOT, draw_pool, load_banks, panel, raw_scenes, rng, series, spec, visits
from campaign_r8 import seal
from experiment import verify
from live_r8 import readers_group
from neurodev_galaxy2.durability import load_json, save_json
from organism import Action, Organism, fit_visit
from organism_r10 import ActiveDevelopmentController
from run_r10 import fingerprint, public_roles
from stats_r8 import ci
from streams import EVAL_IDS, ancestry
from verify_r8 import direct


def audit_reader(rid):
    policy = ActiveDevelopmentController.load()
    candidate = load_json(ART/"selection.json")["candidate"]
    banks = load_banks(rid,(*public_roles("AB"),"A_outside","B_outside"))
    commits = labels = counts = reselected = alternate_labels = 0
    differences = {reg:{ref:[] for ref in ("coverage","uniform")} for reg in ("primary","replica")}
    for reg in REGIMES:
        for order in (0,1):
            env = visits(rid,order,"EVAL",reg,banks)
            _,_,origins = spec(rid,order,"EVAL",reg)
            outside = panel(rid,order,"EVAL",reg,banks[series(reg)+"_outside"],"outside")
            for cap in (1,2):
                name = f"{rid}_{reg}_{order}_{cap}.json"
                records = load_json(ART/"decisions"/name)
                scored = load_json(ART/"scores"/name)
                assert fingerprint(env)==records["stream"]==scored["stream"]
                transfers = {}
                for method in METHODS:
                    model = Organism(cap,"dynamic")
                    previous_tasks, previous_rules = set(), set()
                    transfers[method] = []
                    for t,(v,s,measure) in enumerate(zip(env,records["arms"][method]["stages"],
                                            scored["arms"][method]["rows"],strict=True)):
                        e = v.stream
                        ix = s["indices"]
                        assert s["task"]==e.task and len(set(ix))==len(ix)==16 and ix[:4]==list(range(4))
                        assert np.array_equal(s["labels"],v.pool_y[ix])
                        assert s["cells"]==len(set(observed_cells(v.pool_x[ix])))
                        action = Action(**s["action"])
                        assert action in model.actions()
                        if order==0 and cap==2 and reg=="primary":
                            oracle = LabelOracle(v.pool_y)
                            other,supp = policy.propose(model,t,e.task,e.memory,v.pool_x,oracle.request,method)
                            assert oracle.ordered==ix==supp.indices and other==action
                            reselected += 1
                        for sh in s["shadows"].values():
                            private = sh["indices"]
                            assert len(set(private))==len(private)==16 and min(private)>=0 and max(private)<64
                            assert Action(**sh["action"]) in model.actions()
                            alternate_labels += len(private)
                        model.apply(action,e.task,t)
                        alias = e.task not in previous_tasks and origins[e.task] in previous_rules
                        x,y = outside[e.task]
                        pre = float(np.mean((direct(model.snapshot(),e.task,x)>0)==(y>0)))
                        assert alias==measure["alias"] and measure["pre"]==pre
                        if alias:
                            transfers[method].append(pre)
                        previous_tasks.add(e.task)
                        previous_rules.add(origins[e.task])
                        fit_visit(model,e)
                        model.check()
                        assert model.snapshot()==s["post"]
                        for tag in previous_tasks:
                            x,y = outside[tag]
                            correct = np.count_nonzero((direct(s["post"],tag,x)>0)==(y>0))
                            assert correct==int(measure["old"][str(tag)]*len(y))
                        counts += 1+len(previous_tasks)
                        labels += len(ix)
                        commits += 1
                    assert len(transfers[method])==2
                if reg in differences:
                    for ref in differences[reg]:
                        differences[reg][ref].append(np.mean(transfers[candidate])-np.mean(transfers[ref]))
    return dict(rid=rid,commits=commits,labels=labels,checked_counts=counts,reselected=reselected,
                alternate_labels=alternate_labels,
                differences={k:{r:float(np.mean(x)) for r,x in vals.items()} for k,vals in differences.items()})


@torch.inference_mode()
def audit_raw():
    device = load_json(ART/"environment.json")["device"]
    library,selection = ancestry()
    pick = load_json(ART/"selection.json")["candidate"]
    policy = ActiveDevelopmentController.load()
    checks = []
    for group in range(6):
        ids,readers = readers_group(group,library,selection,device)
        for rid,reader in zip(ids,readers,strict=True):
            for reg in ("primary","replica"):
                c = series(reg)
                banks = load_banks(rid,(*public_roles(c),c+"_outside"))
                raw,err = {},0.
                for role in (c+"_pool",c+"_outside"):
                    raw[role] = {}
                    for family,(x,y) in raw_scenes(rid,role).items():
                        logits = reader(family,x.to(device)).cpu()
                        raw[role][family] = np.stack([logits[y==k].numpy() for k in (0,1)])
                        err = max(err,float(abs(raw[role][family]-banks[role][family]).max()))
                assert err<.001
                env = visits(rid,0,"EVAL",reg,banks)
                _,tasks,_ = spec(rid,0,"EVAL",reg)
                rec = load_json(ART/"decisions"/f"{rid}_{reg}_0_2.json")["arms"][pick]["stages"]
                idx_diff = action_diff = flips = 0
                model = Organism(2,"dynamic")
                for t,(v,s) in enumerate(zip(env,rec,strict=True)):
                    e = v.stream
                    family,rule = tasks[e.task]
                    pool,cells = draw_pool(raw[c+"_pool"],family,rng(rid,c,0,t,"pool"))
                    paid = LabelOracle(2*rule[cells]-1)
                    action, support = policy.propose(model,t,e.task,e.memory,pool,paid.request,pick)
                    idx_diff += int(support.indices!=s["indices"])
                    action_diff += int(action!=Action(**s["action"]))
                    model = Organism.restore(s["post"])
                raw_panel = panel(rid,0,"EVAL",reg,raw[c+"_outside"],"outside")
                cached_panel = panel(rid,0,"EVAL",reg,banks[c+"_outside"],"outside")
                for task,(x,y) in raw_panel.items():
                    cx,cy = cached_panel[task]
                    assert np.array_equal(y,cy)
                    flips += int(np.count_nonzero((model.predict(task,x)>0)!=(direct(rec[-1]["post"],task,cx)>0)))
                checks.append(dict(rid=rid,panel=reg,reader_max_error=err,acquisitions=12,
                                   different_indices=idx_diff,different_actions=action_diff,
                                   predictions=6*512,class_flips=flips))
    return checks


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for key in ("protocol","fit_seal","selection_seal","decisions_seal","complete"):
        verify(load_json(ART/(key+".json"))["files"])
    first_decision = min(p.stat().st_mtime_ns for p in (ART/"decisions").glob("*.json"))
    assert (ART/"selection_seal.json").stat().st_mtime_ns<=first_decision
    for cohort in "AB":
        first_panel = min(p.stat().st_mtime_ns for p in (ART/"sensors"/(cohort+"_outside")).glob("*.json"))
        assert (ART/"decisions_seal.json").stat().st_mtime_ns<=first_panel
    with ProcessPoolExecutor(max_workers=8,mp_context=mp.get_context("spawn")) as pool:
        rows = list(pool.map(audit_reader,EVAL_IDS))
    result = load_json(ART/"summary.json")
    pick = result["campaign"]["candidate"]
    for reg in ("primary","replica"):
        for ref in ("uniform","coverage"):
            expected = result["campaign"]["conditions"][reg]["contrasts"][pick+"-"+ref]["transfer"]
            calc = ci([r["differences"][reg][ref] for r in rows])
            np.testing.assert_allclose([calc["mean"],*calc["ci"]],[expected["mean"],*expected["ci"]],rtol=0,atol=1e-13)
    raw = audit_raw()
    summary = {key:sum(r[key] for r in rows) for key in ("commits","labels","checked_counts","reselected","alternate_labels")}
    summary.update({key:sum(r[key] for r in raw) for key in
                   ("acquisitions","different_indices","different_actions","predictions","class_flips")})
    out = ROOT/"analysis"
    save_json(out/"verification.json",dict(summary=summary,raw=raw,lineages=rows))
    seal(out/"verification_seal.json",[out/"verification.json",ROOT/"verify_r10.py",ART/"complete.json"])
    print(summary)


if __name__=="__main__":
    main()
