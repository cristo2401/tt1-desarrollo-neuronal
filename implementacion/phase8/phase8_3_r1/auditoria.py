"""Verifica fuentes, independencia del soporte, estados físicos y estadística por genealogía."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import numpy as np
from scipy.stats import t
from arena72 import ticket
from base72 import digest,load_json,sha
from design_r2 import read_group
from design_r3 import case,seed
from diseno81 import commit
from motor82 import deck
from vida81 import exams_inputs
from diseno import ARMS,CUTS,DELAY,METHODS,N,OUT,PHYSICAL,TASKS,World,bodies,inherit
from ensayo import simulate,support
from estadistica import CONTRASTS,METRICS


def check_values(a,b):
    np.testing.assert_allclose(a,b,atol=1e-10,rtol=0)


def read(folder,name,contract,prev,cost):
    path=folder/(name+".json.gz")
    meta=load_json(folder/(name+".recibo.json"))
    assert (meta["previous"],meta["contract"],meta["sha"])==(prev,contract,sha(path))
    cost["cpu_s"]+=meta["cpu"]
    cost["peak_mib"]=max(cost["peak_mib"],meta["peak_mib"])
    return read_group(path),meta["sha"]


def activation(scores):
    pair=np.reshape(scores,(2,4,2))
    per_map=(pair[1]-pair[0]).mean(1)
    if per_map.sum()<=0:
        return 0.
    return 1. if sum(per_map>0)>=3 and per_map.sum()>=8 else .5


def measured(raw,w,choices,other,groups):
    scores=[]
    for cut,records in zip(CUTS,raw["records"],strict=True):
        values=[]
        for r in records:
            if w.arrow:
                rivals=exams_inputs(w.glyph(),0,cut,w.rule,"clara")[3]
                margins=np.asarray(r["hits"])[None,:]-rivals
                assert margins.shape==(5,16) and len(r["sha"])==64
            else:
                margins=np.asarray(r["margins"])
                assert margins.shape==(16,) and len(r["action_sha"])==64
            values.append(100*(margins>0).mean()+50*(margins==0).mean())
            check_values(values[-1],r["score"])
        scores.append(values)
    scores=np.asarray(scores).T
    assert raw["address"]==w.address() and raw["start"]==[digest(ch.sealed()) for ch in groups]
    for name in ("adulto","sin_reservorio","sin_basal","fija1"):
        assert raw["records"][0][0]==raw["records"][0][PHYSICAL.index(name)]
    for i,ch in enumerate(groups):
        end=raw["end"][i]
        assert end["birth_seed"]==ch.birth_seed and digest(end["genome"])==digest(ch.genome.to_dict())
        assert end["phenotype"]["member"]["age"]==ch.member.age+(80 if PHYSICAL[i] in DELAY else 96)
        assert end["phenotype"]["pending"] is None and len(raw["practice_sha"][i])==64
    mix=(scores[PHYSICAL.index("fija0")]+scores[PHYSICAL.index("fija1")])/2
    out=[]
    for arm in ARMS:
        selected=({"soporte":choices,"intercambio":other}.get(arm))
        actual=arm if selected is None else {0.:"fija0",.5:"fija05",1.:"fija1"}[selected]
        delayed=actual in DELAY
        s=scores[PHYSICAL.index(actual)]
        first=mix if delayed else s
        head=4*(first[0]+2*first[1]+first[2])
        tail=4*(s[2]+s[3])+8*(s[3]+s[4])+12*(s[4]+s[5])+16*(s[5]+s[6])
        out.append([scores[0,0] if delayed else s[0],s[2],(head+tail)/96,tail/80,s[-1],first[2]])
    return out


def verify_lot(job):
    p,m,stamp=job
    folder=OUT/"vidas"/f"l{p:02d}"/m
    summary=load_json(folder/"resumen.json")
    assert (summary["pod"],summary["method"],summary["registry"])==(p,m,stamp)
    cost=Counter()
    units=[]
    alphas=[]
    seen=set()
    for row in summary["rows"]:
        s,rep=row["side"],row["rep"]
        assert (s,rep) not in seen
        seen.add((s,rep))
        g,cp,packet=inherit(p,m,s)
        base=dict(registry=stamp,parent=digest(cp),genome=g.to_dict(),packet=packet.hex(),rep=rep,side=s)
        contract=digest([base,m,p])
        assert all(digest(row[k])==digest(v) for k,v in base.items()) and row["contract"]==contract
        prefix=f"s{s}m{rep}"
        obs,prev=read(folder,prefix+"_soporte",contract,None,cost)
        assert len(obs)==len(TASKS)
        choices=[]
        for i,rec in enumerate(obs):
            tapes=np.array([[np.frombuffer(bytes.fromhex(t),"i1").reshape(40,2) for t in arm] for arm in rec["tapes"]])
            assert tapes.shape==(2,8,40,2) and np.isin(tapes[:,:,:,0],range(4)).all()
            scores=tapes[:,:,:,1].sum(-1)
            np.testing.assert_array_equal(scores,rec["returns"])
            a=activation(scores)
            assert a==rec["alpha"]==row["alphas"][i]
            choices.append(a)
        alphas.append(choices)
        values=[]
        for i,task in enumerate(TASKS):
            w=World(p,s,rep,task)
            assert obs[i]["address"]==w.address()
            raw,prev=read(folder,prefix+"_"+task,contract,prev,cost)
            twins=bodies(g,cp,packet,w)
            adult=twins[PHYSICAL.index("adulto")].sealed()["phenotype"]["member"]
            for name,keys in (("sin_reservorio",{"seen","memory"}),("sin_basal",{"base"})):
                member=twins[PHYSICAL.index(name)].sealed()["phenotype"]["member"]
                assert all(digest(v)==digest(member[k]) for k,v in adult.items() if k not in keys)
            if p==s==rep==0 and m==METHODS[0]:
                assert digest(simulate(w,g,cp,packet))==digest(raw)
                assert digest(support(w,g,packet))==digest(obs[i])
                cost["full_replay"]+=1
            values.append(measured(raw,w,choices[i],choices[i^1],twins))
            cost["contexts"]+=1
            cost["physical"]+=len(PHYSICAL)
            cost["logical"]+=len(ARMS)
            cost["support"]+=16
            cost["practice"]+=(len(PHYSICAL)-3)*96+3*80
            cost["exam_episodes"]+=len(CUTS)*16*len(PHYSICAL)
            if not w.arrow:
                cost["scouts"]+=8+96+len(CUTS)*16
        assert prev==row["chain"]
        units.append(values)
    assert seen==set(product((0,1),(0,1)))
    return dict(cost),np.mean(units,axis=0).tolist(),alphas


def rng_audit():
    used=set()
    unique=Counter()
    def add(stage,values):
        assert len(values)==len(set(values)) and used.isdisjoint(values)
        used.update(values)
        unique[stage]+=len(values)
    def paired(batch):
        values=[]
        for a,b in zip(batch[::2],batch[1::2],strict=True):
            assert a.world==b.world and (a.seat,b.seat)==(0,1)
            values.extend([a.world,a.actor,a.rival,b.actor,b.rival])
        return values
    for p,s,rep in product(range(N),range(2),range(2)):
        add("nacimiento",[World(p,s,rep,"arena").birth()])
        for name in TASKS:
            w=World(p,s,rep,name)
            addr=w.address()
            if name=="rotadas":
                assert case(addr,p)["turn"]==(1 if rep==0 else 3)
            if w.arrow:
                for stage,block,episodes in (("soporte",7,8),("practica",0,96)):
                    v=[seed(addr,p,"practica",block,i) for i in range(episodes//2)]
                    v.extend(seed(addr,p,0,"movimiento",block,e,role) for e in range(episodes) for role in ("actor","rival"))
                    add(stage,v)
                for cut in CUTS:
                    add("examen",paired([ticket(addr,p,("examen-8.0",0,cut,w.rule),i,z) for i,z in product(range(8),range(2))]))
            else:
                for channel in ("juego","observacion"):
                    add("soporte",paired(deck(addr,"soporte/"+channel,0,-1,0,4)))
                    add("practica",paired(deck(addr,"practica/"+channel,0,-1,0,48)))
                    for cut in CUTS:
                        add("examen",paired(deck(addr,"examen/"+channel,0,cut,0,8)))
    return dict(unique)


def audit(stamp,workers):
    data=load_json(OUT/"resultados.json")
    assert data["source"]==stamp and data["metrics"]==list(METRICS)
    raw=np.asarray(data["units"])
    assert raw.shape==(16,3,4,len(ARMS),len(METRICS))
    cost=Counter()
    jobs=[(p,m,stamp) for p,m in product(range(N),METHODS)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for (p,m,_),(counts,unit,choices) in zip(jobs,pool.map(verify_lot,jobs),strict=True):
            check_values(raw[p,METHODS.index(m)],unit)
            check_values(data["alphas"][p][METHODS.index(m)],choices)
            for k,v in counts.items():
                cost[k]=max(cost[k],v) if k=="peak_mib" else cost[k]+v
    for i,(name,task,left,right,limit,kind) in enumerate(CONTRASTS):
        v=(raw[:,:,task,ARMS.index(left),2]-raw[:,:,task,ARMS.index(right),2]).mean(1)
        est=data["effects"][name]
        critical=t.isf(.05/(2*(4 if i<4 else 3)),N-1)
        half=critical*v.std(ddof=1)/np.sqrt(N)
        check_values(est["values"],v)
        check_values(est["ci"],[v.mean()-half,v.mean()+half])
        th=limit if kind=="ni" else 0
        assert est["passed"]==bool(v.mean()-half>th and min(v[:8].mean(),v[8:].mean())>th and (kind=="ni" or v.mean()>=limit))
    assert cost["contexts"]==768 and cost["full_replay"]==4
    assert data["passed"]==all(data["effects"][c[0]]["passed"] for c in CONTRASTS[:4])
    commit(OUT/"auditoria.json",dict(result=sha(OUT/"resultados.json"),verified=True,costs=cost,seeds=rng_audit()))
    print("Auditoría ·",cost["contexts"],"encuentros de transferencia",flush=True)
