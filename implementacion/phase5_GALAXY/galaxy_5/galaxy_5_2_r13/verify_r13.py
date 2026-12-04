"""Independent phenotype, full-trajectory counterfactual, sensory and sample audits for R13."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import numpy as np
import torch

from active_r10 import LabelOracle
from analysis_r13 import AUTO, name, repeats
from arena_r13 import (ART, CAL_IDS, CAPS, EVAL_IDS, FIT_IDS, MAIN_PANELS, PANELS, PUBLIC, ROOT,
                       J_WEIGHTS, ancestry, banks_for, judge, raw, schedule, sensor_roles, series)
from campaign_r8 import seal
from development import Plan, menu, receipt
from experiment import verify
from followup_r12 import continue_path
from fork_r13 import other_future, reference_path
from live_r8 import readers_group
from neurodev_galaxy2.durability import load_checkpoint, load_json, save_json, worker_lock
from organism import Organism
from policy_r13 import ARMS, CELLS, PRIMARY, TerminalController
from run_r10 import fingerprint
from stats_r8 import ci
from stop_r11 import StoppingController
from train_r12 import WORKERS, configure
from train_r13 import BASE_REPS, RESERVE_REPS, TOTAL_REPS
from trajectory_r12 import score as historic_score
from twins_r12 import fork as historic_local
from verify_r12 import audit_trajectory
from verify_r8 import direct

OUT = ROOT / "analysis"
METRICS = ("J", "transfer", "retention", "early", "acquire", "grow", "avoidable")
MANIFESTS = ("protocol", "fit_seal", "evaluation_design", "selection_seal", "decisions_seal", "complete")


def check_training():
    assert not (set(FIT_IDS)&set(CAL_IDS) or set(FIT_IDS)&set(EVAL_IDS) or set(CAL_IDS)&set(EVAL_IDS))
    source = load_json(ART/"models"/"sample.json")
    selected = {tuple(row[:5]): tuple(row[5:]) for row in source["rows"]}
    assert len(selected)==len(source["rows"])
    totals = defaultdict(Counter)
    strata = defaultdict(Counter)
    for i,rid in enumerate(FIT_IDS):
        for rep in range(TOTAL_REPS):
            record = load_checkpoint(ART/"teacher"/f"{rid}_{rep}.json", device=torch.device("cpu"))
            assert (rid,rep)==(record["reader"],record["rep"])
            offset = 0
            for order,cap,t,n,anchor in record["states"].tolist():
                flags = selected.get((i,rep,order,cap,t), (False,False))
                if rep<BASE_REPS:
                    assert flags==(True,True)
                    groups = ["base"]
                elif rep<BASE_REPS+RESERVE_REPS:
                    groups = ["reserve"]
                    for key,include in zip(("natural","enriched"),flags,strict=True):
                        if include:
                            groups.append(key+"_supplement")
                            strata[key][i,cap,t,n]+=1
                    if all(flags):
                        groups.append("common_supplement")
                else:
                    assert not any(flags)
                    groups = ["internal"]
                groups.extend(key+"_fit" for key,include in zip(("natural","enriched"),flags,strict=True) if include)
                y = record["y"][offset:offset+n].numpy()
                np.testing.assert_allclose(y[:,:,1],np.dot(y[:,:,2:],J_WEIGHTS),rtol=0,atol=3e-15)
                protected = record["kinds"][offset:offset+n].numpy()==1
                flags_y = [False,False]
                if protected.any():
                    flags_y = [max(col[protected])-max(col[~protected])>=.01 for col in y[:,:,1].T]
                count = dict(states=1,alternatives=n,screen_positive=int(flags_y[0]),witness_positive=int(flags_y[1]),
                             both_positive=int(all(flags_y)))
                for g in groups:
                    totals[g].update(count)
                offset+=n
            assert offset==len(record["y"])
    assert strata["natural"]==strata["enriched"]
    official = load_json(ART/"models"/"training.json")
    for k,v in totals.items():
        assert dict(v)==official[k]
    assert sum(totals[g]["alternatives"]*2 for g in ("base","reserve","internal"))==official["action_futures"]
    return dict(training_states=official["states"],action_futures=official["action_futures"],
                matched_reserve_strata=len(strata["natural"]),verified_groups={k:dict(v) for k,v in totals.items()})


def check_reference(original,track,events,supports,cap,counts):
    model = Organism(cap,"dynamic")
    for t,(v,s,paid) in enumerate(zip(events,track,supports,strict=True)):
        e = v.stream
        oracle = LabelOracle(v.pool_y)
        ref = original.propose(model,t,e.task,e.memory,v.pool_x,oracle.request,"fixed8")
        assert oracle.ordered==paid.indices==ref.indices and ref.labels==paid.labels
        assert Plan(ref.action)==Plan.unpack(s["plan"])
        model = Organism.restore(s["post"])
        counts["r11_parity"]+=1


def check_interventions(ctl,s,cap,bank,judges,record,scored,counts,replay):
    paid = [receipt(row) for row in record["public"]]
    trace = record["matched"][record["diagnostic_parent"]]
    if replay:
        paid_check,states = reference_path(ctl.acquisition,s.events,cap)
        assert paid_check==paid
    assert len(record["probes"])==len(scored["forks"])==12
    totals = Counter()
    confidence = []
    for t,(decision,outcome) in enumerate(zip(record["probes"],scored["forks"],strict=True)):
        model = Organism.restore(trace[t-1]["post"]) if t else Organism(cap,"dynamic")
        v = s.events[t]
        tag = v.stream.task
        fr = menu(ctl.acquisition,model,t,tag,v.stream.memory,paid[t].presented(v.pool_x))
        plans = [p.pack() for p in fr.plans]
        assert decision["plans"]==outcome["plans"]==plans and decision["choices"]==outcome["choices"]
        choices = {m:ctl.choose(fr,m) for m in ARMS}
        assert choices==decision["choices"] and plans[choices[record["diagnostic_parent"]]]==trace[t]["plan"]
        values = np.asarray(outcome["outcomes"])
        assert values.shape==(len(plans),2,7) and np.isfinite(values).all()
        j = values[:,:,1]
        np.testing.assert_allclose(j,values[:,:,2:]@J_WEIGHTS,rtol=0,atol=3e-15)
        counts["diagnostic_states"]+=1
        counts["diagnostic_choices"]+=len(choices)
        counts["external_action_futures"]+=len(plans)*2
        protected = [p.protect for p in fr.plans]
        totals["states"]+=1
        if any(protected):
            mask = np.array(protected)
            best_other = np.max(j[~mask],axis=0)
            gaps = np.max(j[mask],axis=0)-best_other
            positive = bool(np.all(gaps>=.01))
            negative = bool(np.all(gaps<=-.01))
            totals.update(eligible=1,first_pos=int(gaps[0]>=.01),second_pos=int(gaps[1]>=.01),
                          positive=int(positive),negative=int(negative))
            signals = {}
            for cell in CELLS:
                cfg = ctl.choice
                advantages = ctl.advantages(fr,cell,cfg["kind"],cfg["form"])
                gap = float(np.max(advantages[mask])-np.max(advantages[~mask]))
                free = ctl.choose(fr,cell,{**cfg,"ratio":0.})
                signals[cell] = dict(gap=gap,protect=bool(mask[choices[cell]]),zero_protect=bool(mask[free]))
            confidence.append(dict(visit=t,actual=gaps.tolist(),signals=signals))
            for m,ix in choices.items():
                if protected[ix]:
                    totals[m+"_true"]+=int(positive)
                    totals[m+"_false"]+=int(negative)
                    totals[m+"_protect"]+=1
                    totals[m+"_near"]+=int(positive and np.max(np.max(j,axis=0)-j[ix])<=.005)
        if replay and t in (2,6,10):
            alt = other_future(ctl.acquisition,s,t,bank,paid,states,cap)
            for f,(events,support) in enumerate(((s.events,paid),alt)):
                for ix,p in enumerate(fr.plans):
                    full = trace[:t]+continue_path(model,ctl.historic,events,support,t,(p,fr.novel),"r11")
                    z = historic_score(full,cap,s.identities,judges[f])["metrics"]
                    local = historic_local(ctl.acquisition,model,p,t,events,support,judges[f])[-1]
                    vector = [local]+[z[k] for k in ("J","transfer","retention","early","acquire","grow")]
                    np.testing.assert_allclose(vector,values[ix,f],rtol=0,atol=1e-13)
                    counts["independent_action_future_replays"]+=1
    return totals,confidence


def audit_reader(rid):
    ctl,original = TerminalController.load(),StoppingController.load()
    bank = banks_for(rid,sensor_roles("AB",(*PUBLIC,"judge","advisor","witness")))
    counts,all_means,all_counts,signals = Counter(),{}, {},[]
    for panel in PANELS:
        sums = {"matched":defaultdict(Counter),"autonomous":defaultdict(Counter)}
        number = {"matched":Counter(),"autonomous":Counter()}
        panel_counts = Counter()
        for rep in repeats(panel):
            for order in (0,1):
                s = schedule(rid,order,"EVAL",panel,rep,bank)
                grade,advisor,witness = [judge(rid,order,"EVAL",panel,rep,bank,r,n)
                                         for r,n in (("judge",512),("advisor",256),("witness",512))]
                for cap in CAPS:
                    file = name(rid,panel,rep,order,cap)
                    rec = load_json(ART/"decisions"/file)
                    results = load_json(ART/"scores"/file)
                    assert (rid,panel,rep,order,cap)==tuple(rec[k] for k in ("reader","panel","rep","order","capacity"))
                    assert fingerprint(s.events)==rec["stream"]==results["stream"]
                    paid = [receipt(x) for x in rec["public"]]
                    check_reference(original,rec["matched"]["r11"],s.events,paid,cap,counts)
                    replay = panel in MAIN_PANELS and rep==0 and order==0 and cap==2
                    for source in sums:
                        for method,track in rec[source].items():
                            actual = audit_trajectory(ctl,method,source,track,results[source][method],cap,s.events,s.identities,
                                                      paid,grade,advisor,replay,counts)
                            sums[source][method].update(actual)
                            number[source][method]+=1
                            counts[source+"_trajectories"]+=1
                    if rec["probes"]:
                        x,rows = check_interventions(ctl,s,cap,bank,[grade,witness],rec,results,counts,replay)
                        panel_counts.update(x)
                        signals.extend(dict(panel=panel,rep=rep,order=order,capacity=cap,**row) for row in rows)
                    else:
                        assert results["forks"]==[]
        all_counts[panel] = dict(panel_counts)
        all_means[panel] = {source:{m:{k:float(v/number[source][m]) for k,v in acc.items()} for m,acc in group.items()}
                            for source,group in sums.items()}
    save_json(OUT/"signals"/(rid+".json"),dict(reader=rid,rows=signals))
    return dict(reader=rid,counts=dict(counts),means=all_means,protection=all_counts)


@torch.inference_mode()
def raw_check(device):
    ctl = TerminalController.load()
    origins = ancestry()
    result = []
    for group in range(6):
        ids,readers = readers_group(group,*origins,device)
        for rid,reader in zip(ids,readers,strict=True):
            for panel in MAIN_PANELS:
                roles = sensor_roles(series(panel),(*PUBLIC,"judge"))
                cached = banks_for(rid,roles)
                live = {}
                error = 0.
                for role in roles:
                    live[role] = {}
                    for family,(x,y) in raw(rid,role).items():
                        z = reader(family,x.to(device)).cpu().numpy()
                        value = np.stack([z[y.numpy()==i] for i in (0,1)])
                        error = max(error,float(np.max(np.abs(value-cached[role][family]))))
                        live[role][family] = value
                assert error<.001
                s = schedule(rid,0,"EVAL",panel,0,live)
                record = load_json(ART/"decisions"/name(rid,panel,0,0,2))["autonomous"][PRIMARY]
                model = Organism(2,"dynamic")
                delta = Counter(actions=0,indices=0,classes=0)
                for t,(v,row) in enumerate(zip(s.events,record,strict=True)):
                    e = v.stream
                    answer = ctl.propose(model,t,e.task,e.memory,v.pool_x,LabelOracle(v.pool_y).request)
                    delta["actions"]+=int(answer.plan!=Plan.unpack(row["plan"]))
                    delta["indices"]+=int(answer.support.indices!=row["indices"])
                    model = Organism.restore(row["post"])
                queries = judge(rid,0,"EVAL",panel,0,live,"judge",512)
                old = judge(rid,0,"EVAL",panel,0,cached,"judge",512)
                for tag,(x,y) in queries.items():
                    cx,cy = old[tag]
                    assert np.array_equal(y,cy)
                    delta["classes"]+=int(np.count_nonzero((model.predict(tag,x)>0)!=(direct(record[-1]["post"],tag,cx)>0)))
                result.append(dict(reader=rid,panel=panel,max_error=error,visits=len(record),classes=sum(len(y) for _,y in queries.values()),
                                   different=dict(delta)))
    return result


def near(est,official):
    np.testing.assert_allclose([est["mean"],*est["ci"]],[official["mean"],*official["ci"]],rtol=0,atol=1e-13)


def check_stats(readers,summary):
    for panel,observed in summary["panels"].items():
        def vals(method,k,source):
            return np.array([r["means"][panel][source][method][k] for r in readers])
        for source,arms,key in (("matched",ARMS,"contrasts"),("autonomous",AUTO,"autonomous_delta")):
            if source=="autonomous" and panel not in MAIN_PANELS:
                continue
            for k in METRICS:
                for m in arms:
                    v = vals(m,k,source)
                    near(ci(v),observed["table" if source=="matched" else "autonomous"][m][k])
                    if m!=PRIMARY:
                        near(ci(vals(PRIMARY,k,source)-v),observed[key][m][k])
        for k in METRICS:
            un,ue,jn,je = [vals(m,k,"matched") for m in CELLS]
            expected = {"objective_natural":jn-un,"objective_enriched":je-ue,"enrichment_u":ue-un,
                        "enrichment_j":je-jn,"objective":(je+jn-ue-un)/2,"enrichment":(je+ue-jn-un)/2,
                        "interaction":je-ue-jn+un}
            for label,vector in expected.items():
                near(ci(vector),observed["factorial"][label][k])
        if panel in MAIN_PANELS:
            measured = Counter()
            for reader in readers:
                measured.update(reader["protection"][panel])
            reported = observed["diagnostic"]
            assert all(measured[k]==reported["counts"][k] for k in ("states","first_pos","second_pos","eligible","positive","negative"))
            for m in ARMS:
                for external,local in (("true","true"),("false","false"),("near_optimal","near"),("protect","protect")):
                    assert measured[m+"_"+local]==reported["arms"][m][external]
                assert measured[m+"_true"]/measured["positive"]==reported["arms"][m]["sensitivity"]["mean"] if measured["positive"] else reported["arms"][m]["sensitivity"]["mean"] is None


def run():
    device = configure()
    with worker_lock(OUT/".audit.lock"):
        end = OUT/"verification_seal.json"
        if end.exists():
            verify(load_json(end)["files"])
            print("Auditoría R13 verificada.",flush=True)
            return
        for key in MANIFESTS:
            verify(load_json(ART/(key+".json"))["files"])
        assert (ART/"selection_seal.json").stat().st_mtime_ns<=min(p.stat().st_mtime_ns for p in (ART/"decisions").glob("*.json"))
        roles = sensor_roles("AB",("judge","advisor","witness"))
        private = [ART/"sensors"/r/(rid+".json") for rid in EVAL_IDS for r in roles]
        assert (ART/"decisions_seal.json").stat().st_mtime_ns<=min(p.stat().st_mtime_ns for p in private)
        training = check_training()
        with ProcessPoolExecutor(max_workers=WORKERS,mp_context=mp.get_context("spawn")) as pool:
            readers = list(pool.map(audit_reader,EVAL_IDS))
        check_stats(readers,load_json(ART/"summary.json"))
        raw_data = raw_check(device)
        counts,raw_counts = Counter(),Counter()
        for row in readers:
            counts.update(row["counts"])
        for row in raw_data:
            raw_counts.update(row["different"])
        expected = (10560,1152,140544,1124352,281088,12672,4608)
        assert tuple(counts[k] for k in ("matched_trajectories","autonomous_trajectories","commits","paid_labels",
                         "state_snapshots","r11_parity","diagnostic_states"))==expected
        assert len(raw_data)==2*len(EVAL_IDS) and not any(raw_counts.values())
        path = OUT/"verification.json"
        save_json(path,dict(counts=dict(counts),training=training,raw_counts=dict(raw_counts),raw=raw_data,lineages=readers))
        seal(end,[ROOT/"verify_r13.py",ART/"complete.json",path,*(OUT/"signals").glob("*.json")])
        print(dict(counts=counts,raw_differences=raw_counts),flush=True)


if __name__=="__main__":
    run()
