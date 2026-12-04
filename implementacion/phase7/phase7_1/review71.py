"""Reconstruct every recorded practice result and every official frozen evaluation from checkpoints."""
from collections import Counter, defaultdict
from time import perf_counter
import json
import numpy as np
from base71 import OUT, ARMS, PANELS, digest, parallel, seal, verify, load_json, save_json
from world71 import Opponent, seed, view_seats, roster, CUTS, RETURN
from arena70 import Arena, Layout
from learner71 import Life
from game71 import play


def rejudge_training(opponent, rows):
    world_keys = [r[0] for r in rows]
    unique, ix = np.unique(np.asarray(world_keys, dtype=np.uint64),return_inverse=True)
    arena = Arena(Layout.seeded(unique).take(ix))
    seat = np.array([r[1] for r in rows])
    player = Opponent(opponent, [r[2] for r in rows])
    tape = np.array([r[3] for r in rows],dtype=int)
    sides = np.arange(len(rows))
    for t in range(arena.horizon):
        rival = player.choose(view_seats(arena.observe(),1-seat))
        actions = np.empty((len(rows),2),dtype=np.int8)
        actions[sides,seat],actions[sides,1-seat] = tape[:,t],rival
        arena.step(actions)
    ref = [r[-1] for r in rows]
    if not np.array_equal(arena.scores[sides,seat]-arena.scores[sides,1-seat],ref):
        raise ValueError("la cinta de práctica difiere del resultado reconstruido")


def physical(s):
    return [(h["serial"],h["routes"],h["touched"],sorted(h["live"]),h["cold"]) for h in s["body"]]


def audit_life(job):
    panel,i = job
    home = OUT/"vidas"/panel/f"{i:03d}"
    verify(home/"sello.json")
    row = load_json(home/"juicio.json")
    roster_ = roster(panel,i)
    assert row["roster"]==roster_
    states={}
    practice=defaultdict(list)
    costs=defaultdict(Counter)
    operations=defaultdict(Counter)
    storage={}
    checkpoint_count=0
    times={}
    for p in sorted((home/"bloques").glob("*.json")):
        block=load_json(p)
        opp,stream,start,stop,mode=block["setup"]
        branch,leg,_=p.stem.rsplit("_",2)
        part=p.stem.rsplit("_",1)[0]
        expected = {"edu":"educacion","A":"practica_A","B":"transferencia","retorno":"retorno"}[leg]
        assert stream==expected and stop==start+4
        rival = {"edu":"azar","A":roster_["A"],"retorno":roster_["A"],
                 "B":roster_["C" if branch=="expuesto_C" else "B"]}[leg]
        assert rival==opp
        for ep,log in enumerate(block["episodes"],start):
            assert len(log["actions"])==len(log["route"])==len(log["probabilities"])==40
            assert np.isin(log["actions"],range(4)).all() and all(0<p<=1 for p in log["probabilities"])
            s=ep%2
            practice[opp].append((seed(panel,i,"map",stream,ep//2),s,seed(panel,i,"opponent",stream,ep//2,s),
                                  log["actions"],log["public_return"]))
            a=log.get("decision")
            if a and leg=="B":
                op=operations[branch]
                op[a["op"]]+=1
                op["retira_"+a["removal"]]+=1
                op["protegido"]+=int(a["protect"])
                op["visitas"]+=1
                assert len(a["support"])==8
            if mode!="frozen":
                assert log["resident"]<=row["cap"] and log["archived"]<=1 and log["reservoir"]==min(48,40*log["age"])
            if leg=="B" and mode!="frozen":
                for k in ("active_parameters","total_parameters","resident","archived"):
                    costs[branch][k+"_sum"]+=log[k]
                costs[branch]["episodes"]+=1
        if leg=="B":
            costs[branch].update(block["seconds"])
            if stop==32:
                storage[branch]=len(json.dumps(block["state"]["memory"],separators=(",",":")).encode())
        states[part,stop]=(block["before"],block["state"])
        for k,v in block["seconds"].items():
            times[k]=times.get(k,0.)+v
        checkpoint_count+=1
    assert sum(map(len,practice.values()))==264
    for name,records in practice.items():
        rejudge_training(name,records)
    for kind in ("dinamico","banco"):
        newborn=Life(kind,row["cap"],str(seed(panel,i,"birth")),load_json(OUT/"registro.json")["calibration"])
        assert states[kind+"_edu",4][0]==digest(newborn.snapshot())
        assert states[kind+"_A",4][0]==digest(states[kind+"_edu",4][1])
        assert states[kind+"_A",8][0]==digest(states[kind+"_A",4][1])
    anchor=states["dinamico_A",8][1]
    score_count=0
    probetime=0.
    def verify_set(state,role,raw):
        nonlocal score_count,probetime
        start=perf_counter()
        terrain="pilares" if role.endswith("_pilares") else "estandar"
        key=role.removesuffix("_pilares")
        result=play(state,roster_.get(key,key),panel,i,"juez_"+terrain,row["pairs"],terrain=terrain)
        probetime+=perf_counter()-start
        assert np.array_equal(result,raw)
        score_count+=len(raw)
    for kind in ("dinamico","banco"):
        verify_set(Life.restore(states[kind+"_edu",4][1]),"A",row["education"][kind]["A"])
    for arm in ARMS:
        initial=states["banco_A",8][1] if arm=="banco" else anchor
        assert row["forks"][arm]==digest(initial)
        prev=initial
        for leg,max_age in (("B",32),("retorno",16)):
            for t in range(4,max_age+1,4):
                before,snap=states[arm+"_"+leg,t]
                assert digest(prev)==before
                if arm=="congelado" and leg=="B":
                    assert digest(snap)==digest(initial)
                if arm=="anatomia":
                    assert physical(snap)==physical(initial) and snap["router"]==initial["router"]
                prev=snap
        raw=row["arms"][arm]
        for t in CUTS:
            m=Life.restore(initial if t==0 else states[arm+"_B",t][1])
            for role,v in raw["B"][str(t)].items():
                verify_set(m,role,v)
        assert raw["recovery"]["0"]==raw["B"]["32"]["A"]
        for t in RETURN[1:]:
            verify_set(Life.restore(states[arm+"_retorno",t][1]),"A",raw["recovery"][str(t)])
    for k,v in row["reference"].items():
        verify_set("recolector",k,v)
    assert score_count == 2*row["pairs"]*(60 if panel=="piloto" else 80)
    return dict(panel=panel,life=i,practice=264,probes=score_count,checkpoints=checkpoint_count,probe_wall=probetime,
                training_cpu=times["cpu"],training_wall=times["play"],update_wall=times["update"],
                cost={k:dict(v) for k,v in costs.items()},operations={k:dict(v) for k,v in operations.items()},
                memory_json_bytes=storage, peak_mib=row["peak_process_mib"])


def audit(workers):
    end=OUT/"auditoria_sello.json"
    if end.exists():
        verify(end)
        return load_json(OUT/"auditoria.json")
    n=load_json(OUT/"registro.json")["size"]["chosen"]["n"]
    groups={}
    for panel,count in (("piloto",8),*((k,n) for k in PANELS)):
        file=OUT/(panel+"_auditoria.json")
        if not file.exists():
            records=parallel(audit_life,[(panel,i) for i in range(count)],workers)
            save_json(file,dict(lives=records))
        else:
            records=load_json(file)["lives"]
        groups[panel]={k:sum(v[k] for v in records) for k in ("practice","probes","checkpoints","probe_wall","training_cpu","training_wall","update_wall")}
        groups[panel]["max_process_rss_mib"]=max(v["peak_mib"] for v in records)
        for k in ("operations","cost"):
            accum=defaultdict(Counter)
            for record in records:
                for arm,counts in record[k].items():
                    accum[arm].update(counts)
            groups[panel][k]={arm:dict(c) for arm,c in accum.items()}
        groups[panel]["median_replay_bytes"]={arm:float(np.median([r["memory_json_bytes"][arm] for r in records])) for arm in ARMS}
    save_json(OUT/"auditoria.json",dict(panels=groups))
    seal(end,[OUT/"auditoria.json",*(OUT/(k+"_auditoria.json") for k in groups),*(OUT/(k+"_sello.json") for k in groups)])
    return load_json(OUT/"auditoria.json")
