"""Auditoría independiente de costes, decisiones, árbitros, bases de azar y contrastes."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import numpy as np
from scipy.stats import t as student
from arena72 import ticket
from base72 import digest, load_json, sha
from cues_r3 import practice_input
from design_r2 import read_group
from design_r3 import seed
from diseno81 import commit
from motor82 import deck
from vida81 import exams_inputs
from analisis_progreso import PRIMARY, SECONDARY
from diseno_progreso import ARMS, CUTS, METHODS, N, OUT, TASKS, World, express, inherit
from vidas_progreso import simulate


def independent_decisions(before, after):
    a, b = [(sum(r[1])-sum(r[0]))/2 for r in (before, after)]
    adaptive = 0 < a < 14
    binary, post, projected = int(a>0), int(b>0), int(4*b-3*a>0)
    def choose(v):
        return [16,v] if adaptive else [4,binary]
    r2 = 0 if a<=0 else (1 if a>=2 else .5)
    return [choose(projected), [4,r2], [0,0], [0,1], [4,binary], choose(binary),
            choose(post), [16,projected], [16,binary], [16,0], [16,1]]


def check_tape(w, encoded, episode):
    tape = np.frombuffer(bytes.fromhex(encoded), dtype="i1").reshape(40,2)
    actions, rewards = tape.T
    assert np.isin(actions,range(4)).all() and np.isin(rewards,(-1,0,1)).all()
    if w.arrow:
        glyphs, _, rival = practice_input(w.address(),w.pod,0,7,episode)
        np.testing.assert_array_equal((actions==np.array(w.labels())[glyphs]).astype(int)-
                                      (rival<.55).astype(int), rewards)
    return int(rewards.sum())


def review(w, raw, g, packet, count):
    assert raw["world"]==w.address() and raw["birth"]==w.birth()
    for name in ("before","after"):
        scores = [[check_tape(w,v,e) for e,v in enumerate(arm)] for arm in raw[name]["tapes"]]
        np.testing.assert_array_equal(scores,raw[name]["scores"])
    assert len(raw["probes"])==4
    for e, pair in enumerate(raw["probes"],2):
        assert len(pair)==2
        for tape in pair:
            check_tape(w,tape,e)
    plans = independent_decisions(raw["before"]["scores"],raw["after"]["scores"])
    assert plans==[raw["decisions"][a] for a in ARMS]
    assert raw["gate"]==(None if plans[0][0]==16 else plans[0][1])
    end_ages = [end["phenotype"]["member"]["age"] for end in raw["end"]]
    assert end_ages==[96,96,92,92,92,84,84]
    for weight, start, end in zip((0,1,0,.5,1,0,1),raw["start"],raw["end"],strict=True):
        assert digest(express(g,w.birth(),packet,weight).sealed())==start
        assert digest(end["genome"])==digest(g.to_dict()) and end["birth_seed"]==w.birth()
        assert end["phenotype"]["pending"] is None
    assert len(raw["tapes"])==7 and all(len(s)==64 for s in raw["tapes"])
    result = []
    for cut,row in zip(CUTS, raw["reads"], strict=True):
        assert len(row)==7
        if cut==0:
            assert row[0]==row[2]==row[5] and row[1]==row[4]==row[6]
        if cut==4:
            assert row[2]==row[5] and row[4]==row[6]
        if w.arrow:
            rivals = exams_inputs(w.glyph(),0,cut,w.rule,"clara")[3]
        scores = []
        for exam in row:
            delta = np.asarray(exam["hits"])[None,:]-rivals if w.arrow else np.asarray(exam["margins"])
            assert delta.shape==((5,16) if w.arrow else (16,))
            score = np.mean((np.sign(delta)+1)*50)
            np.testing.assert_allclose(score,exam["score"],atol=1e-12)
            scores.append(score)
        result.append(scores)
    values = []
    y = np.asarray(result)
    blend = (y[:,5]+y[:,6])/2
    for delay,weight in plans:
        index = {0:{0:0,1:1},4:{0:2,.5:3,1:4},16:{0:5,1:6}}[delay][weight]
        durations, partial = [], []
        for j,(left,right) in enumerate(zip(CUTS[:-1],CUTS[1:],strict=True)):
            c = blend if right<=delay else y[:,index]
            step = (right-left)*(c[j]+c[j+1])/2
            durations.append(step)
            if left>=16:
                partial.append(step)
        values.append([sum(durations)/96,y[-1,index],sum(partial)/80])
        frozen = {0:0,4:4,16:8}[delay]
        discarded_updates = 4 if delay==16 else 0
        assert end_ages[index]+frozen+discarded_updates==96
    count["contexts"]+=1
    count["physical_lives"]+=7
    count["logical_lives"]+=len(plans)
    count["physical_frozen_support"]+=8
    count["physical_updates"]+=sum(end_ages)
    count["physical_exam"]+=len(CUTS)*7*16
    return plans,values


def lot(job):
    p, m, stamp = job
    folder = OUT/"vidas"/f"l{p:02d}"/m
    summary = load_json(folder/"resumen.json")
    assert summary["source"]==stamp
    count = Counter()
    seen = set()
    rows, decisions = [], []
    for meta in summary["cases"]:
        side,rep = meta["side"],meta["rep"]
        assert (side,rep) not in seen
        seen.add((side,rep))
        g,parent,packet = inherit(p,m,side)
        contract = dict(pod=p,regime=m,side=side,rep=rep,registry=stamp,parent=digest(parent),
                        genome=g.to_dict(),packet=packet.hex())
        assert all(digest(v)==digest(meta[k]) for k,v in contract.items()) and len(packet)==128
        chain = None
        cases, actions = [], []
        for name in TASKS:
            w = World(p,side,rep,name)
            tag = f"s{side}m{rep}_{name}"
            path = folder/(tag+".json.gz")
            receipt = load_json(folder/(tag+".recibo.json"))
            assert (receipt["contract"],receipt["previous"],receipt["sha"])==(digest(contract),chain,sha(path))
            chain = receipt["sha"]
            count["cpu_s"]+=receipt["cpu"]
            count["peak_mib"]=max(count["peak_mib"],receipt["peak_mib"])
            raw = read_group(path)
            acts,vals = review(w,raw,g,packet,count)
            if p==side==rep==0 and m==METHODS[0]:
                assert digest(simulate(w,g,packet))==digest(raw)
                count["replays"]+=1
            cases.append(vals)
            actions.append(dict(choices=acts, areas=[v[0] for v in vals],
                                deltas=[(sum(raw[k]["scores"][1])-sum(raw[k]["scores"][0]))/2 for k in ("before","after")]))
        assert meta["chain"]==chain
        rows.append(cases)
        decisions.append(actions)
    assert seen==set(product(range(2),range(4)))
    return count,np.mean(rows,axis=0),decisions


def inventory(world_type, tasks, cuts, support_n):
    seen=set()
    tally=Counter()
    def add(key, items):
        ids=list(items)
        assert len(set(ids))==len(ids) and seen.isdisjoint(ids)
        seen.update(ids)
        tally[key]+=len(ids)
    def paired(batch):
        for a,b in zip(batch[::2],batch[1::2],strict=True):
            assert a.world==b.world and (a.seat,b.seat)==(0,1)
            yield from (a.world,a.actor,a.rival,b.actor,b.rival)
    for p,side,rep in product(range(N),range(2),range(4)):
        add("natal",[world_type(p,side,rep,"arena").birth()])
        for name in tasks:
            w=world_type(p,side,rep,name)
            addr=w.address()
            if w.arrow:
                for phase,block,n in (("lectura_y_sondeo",7,support_n),("practica",0,96)):
                    add(phase,[seed(addr,p,"practica",block,j) for j in range(n//2)])
                    add(phase,[seed(addr,p,0,"movimiento",block,e,k) for e in range(n) for k in ("actor","rival")])
                for cut in cuts:
                    add("examen",paired([ticket(addr,p,("examen-8.0",0,cut,w.rule),j,s)
                                         for j,s in product(range(8),range(2))]))
            else:
                for channel in ("juego","observacion"):
                    add("lectura_y_sondeo",paired(deck(addr,"soporte/"+channel,0,-1,0,4)[:support_n]))
                    add("practica",paired(deck(addr,"practica/"+channel,0,-1,0,48)))
                    for cut in cuts:
                        add("examen",paired(deck(addr,"examen/"+channel,0,cut,0,8)))
    return dict(tally),seen


def audit(stamp,workers):
    from design_short import World as PriorWorld, TASKS as prior_tasks, CUTS as prior_cuts
    r=load_json(OUT/"resultados.json")
    assert r["source"]==stamp
    count=Counter()
    jobs=[(p,m,stamp) for p,m in product(range(N),METHODS)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for (p,m,_),(totals,units,details) in zip(jobs,pool.map(lot,jobs),strict=True):
            j=METHODS.index(m)
            np.testing.assert_allclose(units,r["units"][p][j],atol=1e-10,rtol=0)
            for actual, expected in zip(details,r["detail"][p][j],strict=True):
                for a,b in zip(actual,expected,strict=True):
                    assert a["choices"]==b["decisions"] and a["deltas"]==[b["before"],b["after"]]
                    np.testing.assert_allclose(a["areas"],b["areas"],atol=1e-10,rtol=0)
            for k,v in totals.items():
                count[k]=max(count[k],v) if k=="peak_mib" else count[k]+v
    assert (count["contexts"],count["replays"])==(16*3*2*4*len(TASKS),len(TASKS))
    means=np.array(r["units"]).mean(1)[:,:,:,0]
    for family in (PRIMARY,SECONDARY):
        for name,tasks,ref,kind in family:
            z=np.mean([means[:,i,0]-means[:,i,ARMS.index(ref)] for i in tasks],axis=0)
            est=r["effects"][name]
            d=student.isf(.025/len(family),15)*z.std(ddof=1)/4
            np.testing.assert_allclose(est["values"],z,rtol=0,atol=1e-10)
            np.testing.assert_allclose(est["ci"],[z.mean()-d,z.mean()+d],rtol=0,atol=1e-10)
            p1,p2=z[:8].mean(),z[8:].mean()
            ok=(min(z.mean()-d,p1,p2)>-5) if kind=="ni" else (min(z.mean()-d,p1,p2)>0 and z.mean()>=2)
            assert bool(ok)==est["passed"]
    assert r["passed"]==all(r["effects"][row[0]]["passed"] for row in PRIMARY)
    seeds,r3=inventory(World,TASKS,CUTS,6)
    _,r2=inventory(PriorWorld,prior_tasks,prior_cuts,8)
    assert r3.isdisjoint(r2)
    commit(OUT/"auditoria.json",dict(source=sha(OUT/"resultados.json"),verified=True,cost=count,
           seeds=seeds,r2_disjoint=len(r2),r3_unique=len(r3)))
    print("Auditoría R3 ·",count["contexts"],"encuentros,",count["replays"],"repeticiones físicas",flush=True)
