"""Reconstrucción de trayectorias, marcadores, selección de padres y particiones."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json

import numpy as np
from scipy.stats import spearmanr

from arena72 import ticket
from banco_r1 import effective_stamp, group_contract, jobs, run_block, variant
from base72 import digest, load_json, sha
from birth80 import Child, decode, nacer
from design_r2 import read_group
from design_r3 import seed
from diseno81 import BANKS, CUTS, RUNS, SIZE, commit
from diseno_r1 import (COHORTS, FLOORS, HERE, MAPS, OUT, STAGES, canonical, chronological, group_home,
                       key, register, stream_indices, subjects)
from fiabilidad_r1 import RECIPES, allocations, choose, qualify
from vida81 import exams_inputs


def audit_group(job):
    stage,p,r,i,bank,order = job
    w = canonical(stage,p,r,i,bank)
    curriculum = chronological(w,order)
    home = group_home(*job)
    genes = subjects(r)
    stamp = sha(OUT/("registro_implementacion.json" if stage=="desarrollo" else "eleccion.json"))
    contract = group_contract(w,order,genes,[True]*len(genes),effective_stamp(stage,order,stamp))
    summary = load_json(home/"medidas.json")
    assert summary["contract"]==contract and summary["genome_ids"]==[g.genome_hash for g in genes]
    assert digest(summary["world"])==digest(curriculum.__dict__) and digest(summary["canonical_world"])==digest(w.__dict__)
    newborns = [nacer(g,w.birth_seed) for g in genes]
    assert all(c.member.age==0 and not c.member.body.heads[0].cold for c in newborns)
    ends = [digest(c.sealed()) for c in newborns]
    expressions = [dict(rate=decode(g).rate,margin=decode(g).margin) for g in genes]
    events = [Counter() for _ in genes]
    tapes = [[] for _ in genes]
    area = np.zeros(len(genes))
    masses = np.diff(CUTS)/192.
    total = Counter(groups=1,lives=len(genes))
    previous = None
    for pos,stream in enumerate(stream_indices(order)):
        mark = load_json(home/f"b{pos}.recibo.json")
        raw = home/f"b{pos}.json.gz"
        assert (mark["contract"],mark["sha"],mark["parent"])==(contract,sha(raw),previous)
        body = read_group(raw)
        task = w.order[stream]
        assert (body["block"],body["stream_block"],body["task"])==(pos,stream,task)
        previous = mark["sha"]
        total["cpu"] += mark["cpu"]
        total["rss_max"] = max(total["rss_max"],mark["rss"])
        total["blocks"] += 1
        for j,(row,g,result) in enumerate(zip(body["rows"],genes,summary["entries"],strict=True)):
            checkpoint = row["checkpoint"]
            assert row["start"]==ends[j] and digest(checkpoint)==row["end"]
            ends[j] = row["end"]
            assert checkpoint["genome"]["genome_hash"]==g.genome_hash and checkpoint["expressed"]==expressions[j]
            assert checkpoint["birth_seed"]==w.birth_seed and checkpoint["phenotype"]["pending"] is None
            member = checkpoint["phenotype"]["member"]
            assert member["age"]==96*(pos+1) and member["seen"]==40*member["age"]
            assert row["stored"]<=64 and row["cold"]<=1
            events[j].update(row["events"])
            tapes[j].append(row["practice_sha"])
            total["states"] += 1
            total["practice"] += 96
            total["scout_steps"] += 96*8 if bank=="morpho" else 0
            curve, cuts, final = [], [], {}
            for x in row["exams"]:
                if bank=="flechas":
                    against = exams_inputs(w,stream,x["cut"],x["task"],variant(bank))[3]
                    margins = np.asarray(x["hits"])[None]-against
                else:
                    margins = np.asarray(x["margins"])[None]
                points = (np.sign(margins)+1)*50
                assert points.shape[1]==16 and x["score"]==points.mean()
                assert x["seats"]==[points[:,s::2].mean() for s in (0,1)]
                if bank=="flechas":
                    assert x["levels"]==points.mean(1).tolist()
                    total["extra_payoffs"] += (points.shape[0]-1)*16
                else:
                    total["scout_steps"] += 16*8
                total["exam_games"] += 16
                if x["task"]==task:
                    curve.append(x["score"])
                    cuts.append(x["cut"])
                if x["cut"]==96:
                    final[x["task"]] = x["score"]
            assert cuts==list(CUTS) and curve==result["curves"][pos]
            area[j] += np.dot(np.add(curve[:-1],curve[1:]),masses)/5
            if pos==4:
                assert result["final"]==[final[t] for t in range(3)]
                assert result["terminal"]==np.mean(list(final.values()))
                assert result["retention"]==np.mean([v for t,v in final.items() if t!=task])
    assert previous==summary["chain"]
    for j,row in enumerate(summary["entries"]):
        assert abs(area[j]-row["auc"])<1e-10
        assert dict(events[j])==row["events"] and digest(tapes[j])==row["action_sha"]
    return stage,dict(total)


def address_keys(w):
    """Enumerar las llaves exógenas que realmente usan los dos adaptadores públicos."""
    keys = {w.birth_seed}
    def add_tickets(stream,pairs):
        for pair in range(pairs):
            for seat in (0,1):
                t = ticket(w.panel,w.unit,stream,pair,seat)
                keys.update((t.world,t.actor,t.rival))
    for stream,task in enumerate(w.order):
        if w.bank=="flechas":
            for e in range(96):
                keys.add(seed(w.panel,w.unit,"practica",stream,e//2))
                for who in ("actor","rival"):
                    keys.add(seed(w.panel,w.unit,0,"movimiento",stream,e,who))
        else:
            for component in ("juego","observacion"):
                add_tickets(("practica",component,stream,-1,task),48)
        for cut in CUTS:
            for target in (range(3) if stream==4 and cut==96 else (task,)):
                if w.bank=="flechas":
                    add_tickets(("examen-8.0",stream,cut,target),8)
                else:
                    for component in ("juego","observacion"):
                        add_tickets(("examen",component,stream,cut,target),8)
    return keys


def audit_addresses():
    seen = set()
    per_stage = {}
    for stage in STAGES:
        per_stage[stage] = {}
        for panel in (0,1):
            keys = set()
            for r in RUNS:
                for bank in BANKS:
                    returns = []
                    for i in range(MAPS):
                        w = canonical(stage,panel,r,i,bank)
                        returns.append(w.order[3])
                        addresses = address_keys(w)
                        # Por cada par de asientos hay un mapa y cuatro llaves de movimiento.
                        pairs = 48*5+8*47
                        components = 2 if bank=="morpho" else 1
                        assert len(addresses)==1+components*pairs*5
                        assert keys.isdisjoint(addresses) and seen.isdisjoint(addresses)
                        keys.update(addresses)
                        for order in (0,1):
                            visit = zip(chronological(w,order).order,stream_indices(order),strict=True)
                            assert sorted(visit,key=lambda kv:kv[1])==list(zip(w.order,range(5)))
                    assert sorted(returns)==[0,0,1,1]
            per_stage[stage][str(panel)] = dict(seeds=len(keys),
                sha=sha256(np.asarray(sorted(keys),dtype="<u8").tobytes()).hexdigest())
            seen.update(keys)
    return per_stage


def scipy_rho(x,y):
    return 0. if np.ptp(x)==0 or np.ptp(y)==0 else float(spearmanr(x,y).statistic)


def audit_rankings(stage):
    data = load_json(OUT/(stage+"_resultado.json"))
    traces = read_group(OUT/(stage+"_rankings.json.gz"))
    assert data["rankings"]==sha(OUT/(stage+"_rankings.json.gz")) and data["seal"]==sha(OUT/(stage+"_sellado.json"))
    indexed = defaultdict(list)
    for tr in traces:
        indexed[tr["run"],tr["generation"],tr["recipe"]].append(tr)
    count = 0
    seal = load_json(OUT/(stage+"_sellado.json"))
    for r in RUNS:
        for gen_index,gen in enumerate(COHORTS):
            slice_ = slice(gen_index*SIZE,(gen_index+1)*SIZE)
            life = {}
            for p in (0,1):
                for b,bank in enumerate(BANKS):
                    for i in range(MAPS):
                        for o in (0,1):
                            path = group_home(stage,p,r,i,bank,o)/"medidas.json"
                            assert sha(path)==seal["files"][str(path.relative_to(OUT))]
                            entries = load_json(path)["entries"][slice_]
                            life[p,b,i,o] = np.array([[v["auc"],v["retention"]] for v in entries])
            reference = [np.mean([v[:,0] for k,v in life.items() if k[0]==p],axis=0) for p in (0,1)]
            for recipe in RECIPES:
                trials = indexed[r,gen,recipe]
                assert digest([t["plan"] for t in trials])==digest(allocations(recipe,r))
                measured = defaultdict(list)
                for t in trials:
                    ranks, areas = [], []
                    for p in (0,1):
                        bi = np.array([np.mean([life[p,b,i,o] for i,o in plan],axis=0) for b,plan in enumerate(t["plan"])])
                        scores = bi[:,:,0].mean(0)
                        assert np.allclose(scores,t["auc"][p]) and np.allclose(bi[:,:,1],t["retention"][p])
                        tie = np.random.default_rng(key(stage,p,r,gen,"empate")).permutation(SIZE)
                        def comparison(j):
                            loss = sum(max(0,FLOORS[bank]-bi[b,j,1]) for b,bank in enumerate(BANKS))
                            return loss,-scores[j],tie[j]
                        rank = sorted(range(SIZE),key=comparison)
                        assert rank==t["ranking"][p] and rank[:2]==t["parents"][p]
                        ranks.append(rank[:2])
                        areas.append(scores)
                    independent = dict(rho=scipy_rho(*areas),padres=len(set(ranks[0]).intersection(ranks[1]))/2,
                        ganancia=np.mean([reference[1-p][ranks[p]].mean()-reference[1-p].mean() for p in (0,1)]))
                    for k,v in independent.items():
                        assert abs(v-t["metrics"][k])<1e-10
                        measured[k].append(v)
                    count += 1
                for k,vs in measured.items():
                    target = data["cohorts"][str(gen)]["recipes"][recipe][k]["runs"][r]
                    assert abs(np.mean(vs)-target)<1e-10
    return count


def audit(workers):
    stamp = register()
    original = json.loads((HERE/"registro_tecnico/primeros_lotes.json").read_text())
    assert len(original)==96 and all(sha(HERE/k)==v for k,v in original.items())
    choice = load_json(OUT/"eleccion.json")
    assert choice["upstream"]==sha(OUT/"desarrollo_resultado.json")
    assert choose(load_json(OUT/"desarrollo_resultado.json")["cohorts"]["3"]["recipes"])==(choice["recipe"],choice["development_met"])
    decision = load_json(OUT/"decision.json")
    assert decision["chosen"]==sha(OUT/"eleccion.json") and decision["confirmation"]==sha(OUT/"confirmacion_resultado.json")
    stats = load_json(OUT/"confirmacion_resultado.json")["cohorts"]["3"]["recipes"][choice["recipe"]]
    assert decision["checks"]==qualify(stats) and decision["repeat_evolution"]==all(decision["checks"].values())
    if not decision["repeat_evolution"]:
        assert not (OUT/"competicion").exists()
    counts = {s:Counter() for s in STAGES}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for s,rec in pool.map(audit_group,[j for s in STAGES for j in jobs(s)],chunksize=3):
            peak = max(counts[s]["rss_max"],rec.pop("rss_max"))
            counts[s].update(rec)
            counts[s]["rss_max"] = peak
    rankings, replay = {}, []
    for s in STAGES:
        expected = stamp if s=="desarrollo" else sha(OUT/"eleccion.json")
        assert load_json(OUT/(s+"_sellado.json"))["registry"]==expected
        total = counts[s]
        assert total["lives"]==len(jobs(s))*len(COHORTS)*SIZE
        assert (total["states"],total["practice"],total["exam_games"])==tuple(total["lives"]*k for k in (5,480,752))
        rankings[s] = audit_rankings(s)
        for bank in BANKS:
            w = canonical(s,0,0,0,bank)
            home = group_home(s,0,0,0,bank,1)
            first = read_group(home/"b0.json.gz")
            cs = [Child.rehydrate(x["checkpoint"]) for x in first["rows"]]
            later = run_block(w,1,1,cs,[True]*len(cs))
            assert digest(later)==digest(read_group(home/"b1.json.gz"))
            replay.append(dict(stage=s,bank=bank,order=1,position=1,stream=0,slots=len(cs),digest=digest(later)))
    partitions = audit_addresses()
    record = dict(verified=True,decision=sha(OUT/"decision.json"),counts=counts,rankings=rankings,
                  partitions=partitions,replay=replay,original_groups=len(original))
    commit(OUT/"auditoria.json",record)
    print(f"Auditados {sum(c['states'] for c in counts.values())} estados y {sum(rankings.values())} clasificaciones.",flush=True)
