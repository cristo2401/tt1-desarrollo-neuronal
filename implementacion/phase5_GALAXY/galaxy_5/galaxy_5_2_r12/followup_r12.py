"""Fresh full-length forks and a fixed-model audit of rare protected-adaptation opportunities."""
from collections import Counter

import numpy as np
import torch

from active_r10 import LabelOracle
from campaign_r8 import seal, tree
from controlled_r12 import PUBLIC_ROLES, prepare, request
from development import Plan, advance, commit, common_support, menu, receipt
from experiment import verify
from live_r8 import readers_group
from neurodev_galaxy2.durability import load_checkpoint, load_json, save_checkpoint, save_json, worker_lock
from organism import Organism
from policy_r12 import DevelopmentController
from report_r12 import estimate, stem
from train_r12 import configure, parallel
from trajectory_r12 import score, trajectory
from verify_r8 import direct
from world_r12 import ART,CAPS,EVAL_IDS,PUBLIC,ROOT,ancestry,banks_for,judge_for,raw,world

OUT = ROOT/"analysis"/"continuation"
REPETITION = 29011
TAGS = ("r11","long")


@torch.inference_mode()
def encode_new(roles,device):
    library,choice = ancestry()
    for group in range(6):
        ids,readers = readers_group(group,library,choice,device)
        for rid,reader in zip(ids,readers,strict=True):
            for role in roles:
                path = OUT/"sensors"/role/(rid+".json")
                if path.exists():
                    continue
                data = {}
                for family,(x,y) in raw(rid,"D_"+role).items():
                    z = reader(family,x.to(device)).cpu()
                    assert torch.isfinite(z).all()
                    data[family] = torch.stack([z[y==bit] for bit in (0,1)])
                save_checkpoint(path,dict(reader=rid,role=role,**data))


def fresh_banks(rid,roles):
    bank = {}
    for role in roles:
        z = load_checkpoint(OUT/"sensors"/role/(rid+".json"),device=torch.device("cpu"))
        assert (rid,role)==(z["reader"],z["role"])
        bank["A_"+role] = {k:z[k].numpy() for k in ("G","S")}
    return bank


def continue_path(model,ctl,events,paid,t,head,method):
    model = model.clone()
    path = []
    for j in range(t,len(events)):
        visit,e = events[j],events[j].stream
        if j==t:
            choice,novel = head
        else:
            fr = menu(ctl.acquisition,model,j,e.task,e.memory,paid[j].presented(visit.pool_x))
            choice,novel = fr.plans[ctl.choose(fr,method)],fr.novel
        guard = commit(model,choice,e.task,j,e.memory)
        advance(model,e,guard,end=4)
        early = model.snapshot()
        advance(model,e,guard,first=4)
        path.append(dict(task=e.task,plan=choice.pack(),novel=novel,indices=paid[j].indices,
                   labels=paid[j].labels,fourth=early,post=model.snapshot()))
    return path


def make_decisions(rid):
    ctl = DevelopmentController.load()
    bank = fresh_banks(rid,PUBLIC)
    for order in (0,1):
        env,_ = world(rid,order,"EVAL","main",bank,REPETITION)
        for cap in CAPS:
            path = OUT/"decisions"/stem(rid,"new",order,cap)
            if path.exists():
                load_json(path)
                continue
            paid = common_support(ctl.acquisition,env,cap)
            original = trajectory(ctl,env,cap,"long",paid)
            changed = []
            for t in range(8):
                e = env[t].stream
                initial = Organism.restore(original[t-1]["post"]) if t else Organism(cap,"dynamic")
                fr = menu(ctl.acquisition,initial,t,e.task,e.memory,paid[t].presented(env[t].pool_x))
                chosen = {m:fr.plans[ctl.choose(fr,m)] for m in TAGS}
                assert chosen["long"]==Plan.unpack(original[t]["plan"])
                if chosen["long"]==chosen["r11"]:
                    continue
                paths = {}
                for m in TAGS:
                    for continuation in TAGS:
                        tr = continue_path(initial,ctl,env,paid,t,(chosen[m],fr.novel),continuation)
                        if m==continuation=="long":
                            assert tr==original[t:]
                        else:
                            paths[m+"_"+continuation] = tr
                changed.append(dict(visit=t,paths=paths))
            save_json(path,dict(reader=rid,order=order,cap=cap,original=original,changed=changed))


def anchor_value(stage,anchors,judge):
    return float(np.mean([np.mean((direct(stage["post"],tag,judge[tag][0])>0)==(judge[tag][1]>0)) for tag in sorted(anchors)]))


def interpret(rid):
    target = OUT/"scores"/(rid+".json")
    if target.exists():
        load_json(target)
        return
    bank = fresh_banks(rid,("judge",))
    rows = []
    for o in (0,1):
        judge = judge_for(rid,o,"EVAL","main",bank,"judge",REPETITION)
        from world_r12 import design
        ids = design(rid,o,"EVAL","main",REPETITION)[2]
        for c in CAPS:
            z = load_json(OUT/"decisions"/stem(rid,"new",o,c))
            original = z["original"]
            for forked in z["changed"]:
                t, paths = forked["visit"], forked["paths"]
                tags = {s["task"] for s in original[:t+1]}
                tag = original[t]["task"]
                for follow in TAGS:
                    outcomes = {}
                    for head in TAGS:
                        suffix = original[t:] if head==follow=="long" else paths[head+"_"+follow]
                        full = original[:t]+suffix
                        report = score(full,c,ids,judge)
                        now = report["rows"][t]
                        base = anchor_value(full[t],tags-{tag},judge) if tags-{tag} else now["learned"]
                        retention = {f"anchors_{h}":anchor_value(full[t+h],tags,judge) for h in (2,4)}
                        retention["anchors_end"] = anchor_value(full[-1],tags,judge)
                        partial = .25*now["arrival"]+.10*(now["early"]+now["learned"])+.25*base-.015*(now["action"]=="grow")
                        outcomes[head] = dict(**retention,U2=partial+.30*retention["anchors_2"],
                                     Uend=partial+.30*retention["anchors_end"],J=report["metrics"]["J"])
                    rows.append(dict(order=o,cap=c,visit=t,follow=follow,
                                     delta={k:outcomes["long"][k]-outcomes["r11"][k] for k in outcomes["long"]}))
    save_json(target,dict(reader=rid,states=32,rows=rows))


def protection_event(ctl,frame,scored,counter):
    val = np.array(scored["outcomes"])[:,-1]
    ix = np.array([p.kind=="adapt" for p in frame.plans])
    if not ix.any() or val[ix].max()-val[~ix].max()<.01:
        return
    assert frame.plans[ctl.choose(frame)].pack()==scored["plans"][scored["choices"]["long"]]
    counter["clear"]+=1
    without = dict(ctl.config["long"],margin=0.)
    if frame.plans[ctl.choose(frame,"long",without)].kind=="adapt":
        counter["zero_margin"]+=1
    if frame.plans[ctl.choose(frame)].kind=="adapt":
        counter["chosen"]+=1


def protected_opportunities(rid):
    target = OUT/"protection"/(rid+".json")
    if target.exists():
        load_json(target)
        return
    ctl = DevelopmentController.load()
    old = banks_for(rid,["A_"+p for p in PUBLIC]+["B_"+p for p in PUBLIC])
    counters = {"main":Counter(),"replica":Counter(),"fixtures":Counter()}
    for panel in ("main","replica"):
        env,_ = world(rid,0,"EVAL",panel,old)
        for c in CAPS:
            name = stem(rid,panel,0,c)
            z = load_json(ART/"decisions"/name)
            forks = load_json(ART/"scores"/name)["forks"]
            m = Organism(c,"dynamic")
            for t,v in enumerate(env):
                e = v.stream
                f = menu(ctl.acquisition,m,t,e.task,e.memory,receipt(z["public"][t]).presented(v.pool_x))
                protection_event(ctl,f,forks[t],counters[panel])
                m = Organism.restore(z["matched"]["long"][t]["post"])
    old = banks_for(rid,PUBLIC_ROLES)
    data = load_json(ART/"fixtures"/(rid+".json"))["rows"]
    scored = load_json(ART/"fixture_scores"/(rid+".json"))["rows"]
    last = None
    for r,s in zip(data,scored,strict=True):
        rep,c,j = r["rep"],r["count"],r["j"]
        target_values = np.array(s["outcomes"])[:,-1]
        mask = np.array([Plan.unpack(p).kind=="adapt" for p in s["plans"]])
        if not mask.any() or target_values[mask].max()-target_values[~mask].max()<.01:
            continue
        if (rep,c)!=last:
            m,b,k,rules = prepare(rid,rep,c,old)
            last = (rep,c)
        env,_ = request(rid,rep,c,j,old,b,k,rules)
        v = env[0]
        f = menu(ctl.acquisition,m,c,3,v.stream.memory,receipt(r["receipts"][0]).presented(v.pool_x))
        protection_event(ctl,f,s,counters["fixtures"])
    save_json(target,dict(reader=rid,counts={k:dict(v) for k,v in counters.items()}))


def main():
    device = configure()
    with worker_lock(OUT/".lock"):
        registered = OUT/"design.json"
        seal(registered,[ROOT/"FOLLOWUP.md",ROOT/"followup_r12.py",ART/"complete.json",ROOT/"analysis"/"verification_seal.json"])
        end = OUT/"complete.json"
        if end.exists():
            verify(load_json(end)["files"])
            return
        committed = OUT/"decision_seal.json"
        if not committed.exists():
            encode_new(PUBLIC,device)
            parallel(make_decisions,EVAL_IDS)
            seal(committed,[registered,*tree(OUT/"decisions"),*(p for role in PUBLIC for p in tree(OUT/"sensors"/role))])
        verify(load_json(committed)["files"])
        encode_new(("judge",),device)
        parallel(interpret,EVAL_IDS)
        parallel(protected_opportunities,EVAL_IDS)
        entries = [load_json(OUT/"scores"/(rid+".json")) for rid in EVAL_IDS]
        assert all(r["states"]==32 for r in entries)
        results = {}
        for follow in TAGS:
            groups = [[v for v in r["rows"] if v["follow"]==follow] for r in entries]
            keys = ("U2","Uend","anchors_2","anchors_4","anchors_end","J")
            results[follow] = {k:estimate([sum(x["delta"][k] for x in group)/32 for group in groups]) for k in keys}
        counters = {}
        checks = [load_json(OUT/"protection"/(rid+".json"))["counts"] for rid in EVAL_IDS]
        for field in ("main","replica","fixtures"):
            counts = Counter()
            for ck in checks:
                counts.update(ck[field])
            counters[field] = dict(counts)
        save_json(OUT/"summary.json",dict(states=32*len(entries),changed=sum(len(e["rows"])//2 for e in entries),effects=results,protection=counters))
        seal(end,tree(OUT))
        verify(load_json(end)["files"])
        print("Seguimiento prospectivo y diagnóstico de protección completados.",flush=True)


if __name__=="__main__":
    main()
