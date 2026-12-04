"""Arbitraje, separación de semillas y reconstrucción de efectos sin las rutinas estadísticas principales."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import numpy as np
from scipy.stats import t
from arena72 import ticket
from banks80 import arrow_policy,view
from base72 import digest,load_json,sha
from cues_r3 import practice_input
from design_r2 import read_group
from design_r3 import case,seed
from diseno81 import commit
from motor82 import deck
from vida81 import arrow_cue,arrow_features,exams_inputs
from design_short import ADULT,ALPHAS,ARMS,CUTS,METHODS,N,OUT,TASKS,World,adult_twins,express,inherit
from juegos import support
from vidas import simulate
from stats_short import MID,PRIMARY


def close(a,b):
    np.testing.assert_allclose(a,b,atol=1e-9,rtol=0)


def read(folder,tag,stamp,prev,cost):
    path=folder/(tag+".json.gz")
    meta=load_json(folder/(tag+".recibo.json"))
    assert (meta["contract"],meta["previous"],meta["sha"])==(stamp,prev,sha(path))
    cost["cpu_seconds"]+=meta["cpu"]
    cost["peak_mib"]=max(cost["peak_mib"],meta["peak_mib"])
    return read_group(path),meta["sha"]


def audit_support(w,raw):
    trace=np.array([[np.frombuffer(bytes.fromhex(h),np.int8).reshape(40,2) for h in arm] for arm in raw["tapes"]])
    assert trace.shape==(2,8,40,2) and np.isin(trace[:,:,:,0],range(4)).all()
    rewards=trace[:,:,:,1]
    assert np.isin(rewards,(-1,0,1)).all()
    if w.arrow:
        for e in range(8):
            obs,_,opp=practice_input(w.address(),w.pod,0,7,e)
            right=np.array(w.labels())[obs]
            expected=(trace[:,e,:,0]==right).astype(int)-(opp<.55).astype(int)
            np.testing.assert_array_equal(expected,rewards[:,e])
    r=rewards.sum(-1)
    np.testing.assert_array_equal(r,raw["scores"])
    result=[]
    for maps in (1,4):
        diffs=(r[1,:2*maps]-r[0,:2*maps]).reshape(maps,2).sum(1)/2
        a=0. if sum(diffs)<=0 else (1. if sum(diffs)>=2*maps and 4*(diffs>0).sum()>=3*maps else .5)
        result.append(a)
    assert result==[raw["short"],raw["long"]]
    return result


def direct_metrics(y,frozen,b=0):
    area=0.
    tail=0.
    for j,(a,z) in enumerate(zip(CUTS[:-1],CUTS[1:],strict=True)):
        line=frozen if z<=b else y
        piece=(line[j]+line[j+1])*(z-a)/2
        area+=piece
        if a>=16:
            tail+=piece
    return [area/96,y[-1],tail/80,(y if b<=4 else frozen)[1],y[3]]


def armed_scores(ys,choices):
    sa,la=choices
    readout=[]
    frozen=(ys[6]+ys[8])/2
    fixed=[(0,a) for a in ALPHAS]+[(4,a) for a in ALPHAS]+[(16,a) for a in ALPHAS]
    for budget,a in [(4,sa),(16,la),(16,sa),(4,float(sa!=0)),*fixed]:
        physical=fixed.index((budget,a))
        readout.append(direct_metrics(ys[physical],frozen,budget))
    adult=[direct_metrics(y,frozen) for y in ys[9:]]
    return np.asarray(readout),adult


def measure(raw,w,choices,gen,cp,payload,cost):
    regular=[express(gen,w.birth(),payload,a) for _ in range(3) for a in ALPHAS]
    if w.task=="rotadas":
        twins,changed=adult_twins(w,gen,cp,payload)
        regular.extend(twins)
        assert raw["changed"]==changed
        cost["route_changed"]+=int(changed)
    assert raw["world"]==w.address() and raw["start"]==[digest(c.sealed()) for c in regular]
    sizes=[96]*3+[92]*3+[80]*3+([96]*4 if w.task=="rotadas" else [])
    assert len(raw["records"])==8 and len(raw["end"])==len(sizes)
    rows=[]
    for e,tests in zip(CUTS,raw["records"],strict=True):
        scores=[]
        for test in tests:
            if w.arrow:
                rivals=exams_inputs(w.glyph(),0,e,w.rule,"clara")[3]
                diff=np.array(test["hits"])[None,:]-rivals
                assert diff.shape==(5,16)
            else:
                diff=np.asarray(test["margins"])
                assert diff.shape==(16,)
            value=(100*(diff>0)+50*(diff==0)).mean()
            close(value,test["score"])
            scores.append(value)
        for j in range(3):
            if e==0:
                assert tests[j]==tests[3+j]==tests[6+j]
            if e<=4:
                assert tests[3+j]==tests[6+j]
        if w.task=="rotadas" and e==0:
            assert all(t==tests[2] for t in tests[9:])
        assert len(scores)==len(sizes)
        rows.append(scores)
    for i,(end,size,original) in enumerate(zip(raw["end"],sizes,regular,strict=True)):
        assert end["phenotype"]["member"]["age"]==size+original.member.age
        assert end["phenotype"]["pending"] is None and end["birth_seed"]==w.birth()
        assert digest(end["genome"])==digest(gen.to_dict()) and len(raw["tapes"][i])==64
        tally=raw["events"][i]
        assert sum(v for k,v in tally.items() if k.startswith("partidas_rama_"))==size
        assert tally["revisiones"]==(6 if i in (9,10) else 1)
    if w.task=="rotadas" and not raw["changed"]:
        for i,j in ((9,10),(11,12)):
            assert raw["tapes"][i]==raw["tapes"][j] and raw["end"][i]==raw["end"][j]
    cost["contexts"]+=1
    cost["physical"]+=len(sizes)
    cost["logical"]+=len(ARMS)+(4 if w.task=="rotadas" else 0)
    cost["practice"]+=sum(sizes)
    cost["support"]+=16
    cost["exam"]+=len(CUTS)*16*len(sizes)
    if not w.arrow:
        cost["scouts"]+=8+96+len(CUTS)*16
    if w.arrow:
        cue=arrow_cue(w.glyph(),"clara",w.rule,0,"publica",0)
        x=arrow_features(cue)
        success=[100*arrow_policy(view(c,cue),x)[1][np.arange(4),w.labels()].mean() for c in regular[:3]]
    else:
        success=None
    values,adult=armed_scores(np.array(rows).T,choices)
    return values,adult,success


def lot(job):
    p,m,stamp=job
    folder=OUT/"vidas"/f"l{p:02d}"/m
    summary=load_json(folder/"resumen.json")
    assert (summary["source"],summary["pod"],summary["method"])==(stamp,p,m)
    units,adults,alphas,glyphs,conditional=[],[],[],[],[]
    cost=Counter()
    seen=set()
    for row in summary["rows"]:
        s,rep=row["side"],row["rep"]
        assert (s,rep) not in seen
        seen.add((s,rep))
        g,cp,packet=inherit(p,m,s)
        base=dict(registry=stamp,parent=digest(cp),genome=g.to_dict(),packet=packet.hex(),rep=rep,side=s)
        stamp2=digest([base,m,p])
        assert stamp2==row["contract"] and all(digest(v)==digest(row[k]) for k,v in base.items())
        prefix=f"s{s}m{rep}"
        obs,prev=read(folder,prefix+"_soporte",stamp2,None,cost)
        assert len(obs)==len(TASKS)
        by_task,choice,probes,context_stats=[],[],{},[]
        for j,name in enumerate(TASKS):
            w=World(p,s,rep,name)
            pair=audit_support(w,obs[j])
            assert pair==row["choices"][j]
            raw,prev=read(folder,prefix+"_"+name,stamp2,prev,cost)
            values,adult,success=measure(raw,w,pair,g,cp,packet,cost)
            if name=="rotadas":
                adults.append(adult)
            if success is not None:
                probes[name]=success
            if p==s==rep==0 and m==METHODS[0]:
                assert digest(support(w,g,packet))==digest(obs[j])
                assert digest(simulate(w,g,cp,packet))==digest(raw)
                cost["full_replays"]+=1
            choice.append(pair)
            by_task.append(values)
            # Conservar la respuesta de cada misma vida para estimaciones condicionales.
            context_stats.append(values[:,0].tolist())
        assert prev==row["chain"]
        units.append(by_task)
        alphas.append(choice)
        glyphs.append(probes)
        conditional.append(context_stats)
    assert seen==set(product(range(2),range(4)))
    return dict(cost),np.mean(units,0).tolist(),np.mean(adults,0).tolist(),alphas,glyphs,conditional


def rng_audit():
    seen=set()
    groups=Counter()
    def add(name,seq):
        seq=list(seq)
        assert len(seq)==len(set(seq)) and seen.isdisjoint(seq)
        seen.update(seq)
        groups[name]+=len(seq)
    def keys(batch):
        for a,b in zip(batch[::2],batch[1::2],strict=True):
            assert a.world==b.world and (a.seat,b.seat)==(0,1)
            yield from (a.world,a.actor,a.rival,b.actor,b.rival)
    for p,s in product(range(N),range(2)):
        for rep in range(4):
            add("natal",[World(p,s,rep,"arena").birth()])
            for task in TASKS:
                w=World(p,s,rep,task)
                addr=w.address()
                if w.arrow:
                    assert set(w.labels())==set(range(4))
                    if task=="rotadas":
                        assert case(addr,p)["turn"]==(1 if rep%2==0 else 3)
                    for label,b,n in (("soporte",7,8),("practica",0,96)):
                        ids=[seed(addr,p,"practica",b,k) for k in range(n//2)]
                        ids.extend(seed(addr,p,0,"movimiento",b,e,a) for e in range(n) for a in ("actor","rival"))
                        add(label,ids)
                    for e in CUTS:
                        add("examen",keys([ticket(addr,p,("examen-8.0",0,e,w.rule),k,z) for k,z in product(range(8),range(2))]))
                else:
                    for chan in ("juego","observacion"):
                        add("soporte",keys(deck(addr,"soporte/"+chan,0,-1,0,4)))
                        add("practica",keys(deck(addr,"practica/"+chan,0,-1,0,48)))
                        for e in CUTS:
                            add("examen",keys(deck(addr,"examen/"+chan,0,e,0,8)))
        for task,f in (("una",1),("dos",2)):
            fixed=np.array([World(p,s,r,task).labels() for r in range(4)])==np.arange(4)
            assert (fixed.sum(0)==f).all() and (fixed.sum(1)==f).all()
    return dict(groups)


def audit(stamp,workers):
    r=load_json(OUT/"resultados.json")
    assert r["source"]==stamp
    jobs=[(p,m,stamp) for p,m in product(range(N),METHODS)]
    count=Counter()
    glyphs,detail=[],[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for (p,m,_),(cost,u,ad,a,probes,ctx) in zip(jobs,pool.map(lot,jobs),strict=True):
            j=METHODS.index(m)
            for name,expected in (("units",u),("adult",ad),("alphas",a)):
                close(r[name][p][j],expected)
            for k,v in cost.items():
                count[k]=max(count[k],v) if k=="peak_mib" else count[k]+v
            glyphs.append(probes)
            detail.append(ctx)
    assert (count["contexts"],count["full_replays"])==(2304,6)
    means=np.asarray(r["units"]).mean(1)[:,:,:,0]
    grown=np.asarray(r["adult"]).mean(1)[:,:,0]
    zcols={}
    for label,task,lhs,rhs,_,_ in (*PRIMARY,*MID):
        zcols[label]=means[:,task,ARMS.index(lhs)]-means[:,task,ARMS.index(rhs)]
    zcols.update(calendario=grown[:,0]-grown[:,2],rutas=grown[:,0]-grown[:,1],
                 interaccion=grown[:,0]-grown[:,2]-grown[:,1]+grown[:,3])
    for name,z in zcols.items():
        est=r["effects"][name]
        half=t.isf(.05/(2*(3 if name in ("calendario","rutas","interaccion") else 4)),N-1)*z.std(ddof=1)/4
        close(est["values"],z)
        close(est["ci"],[z.mean()-half,z.mean()+half])
        bound=est["bound"] if est["kind"]=="ni" else 0.
        flag=None if name=="interaccion" else bool(z.mean()-half>bound and min(z[:8].mean(),z[8:].mean())>bound and (est["kind"]=="ni" or z.mean()>=est["bound"]))
        assert flag==est["passed"]
    assert r["passed"]==all(r["effects"][z[0]]["passed"] for z in PRIMARY)
    commit(OUT/"auditoria.json",dict(source=sha(OUT/"resultados.json"),verified=True,cost=count,
          seeds=rng_audit(),glyphs=glyphs,context_areas=detail))
    print("Auditoría R2 ·",count["contexts"],"encuentros verificados",flush=True)
