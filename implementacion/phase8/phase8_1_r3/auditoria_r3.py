"""Comprobación independiente de dosis, marcadores, umbrales, particiones y selección."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
from scipy.stats import t as student
from arena72 import ticket
from base72 import digest, load_json, sha
from birth80 import Child, decode, descendiente, nacer
from design_r2 import read_group
from diseno81 import CUTS, RUNS, commit
from diseno_arena import Cell, PANEL_REPS as R2_PANELS, practice_tickets
from diseno_r3 import ARMS, CANDIDATES, CONFIRM, DOSES, FROZEN, LOCI, OUT, PANELS, SHAM, Trial, genomes, key, register, trials
from mecanismos_r3 import assess
from simulacion_r3 import METRICS, ObservedChild, block, contract, newborns


def audit_trial(c):
    name="mecanismos.json" if c.panel=="desarrollo" else "eleccion.json"
    contract_id=contract(c,sha(OUT/name))
    home=c.home()
    summary=load_json(home/"resumen.json")
    assert summary["contract"]==contract_id and summary["fields"]==list(METRICS)
    xs=newborns(c)
    assert all(ch.member.age==0 and not ch.member.body.heads[0].cold for ch in xs)
    natal=[digest(ch.sealed()) for ch in xs]
    starts=natal.copy()
    previous=None
    integrals=np.zeros((len(xs),2,5))
    finals=np.zeros((len(xs),2,3))
    menus=Counter()
    events=[Counter() for _ in xs]
    divs=[{k:[] for k in ("practica","examen","cuerpo")} for _ in xs]
    count=Counter(groups=1,lives=len(xs),candidates=len(CANDIDATES),frozen=1,neutral_copy=1)
    for pos,(stream,task) in enumerate(zip(c.streams(),c.tasks(),strict=True)):
        raw=home/f"b{pos}.json.gz"
        mark=load_json(home/f"b{pos}.recibo.json")
        assert (mark["contract"],mark["previous"],mark["sha"])==(contract_id,previous,sha(raw))
        previous=mark["sha"]
        b=read_group(raw)
        assert (b["stream"],b["task"],b["position"])==(stream,task,pos)
        assert len(b["rows"])==len(ARMS)
        count["cpu_sec"]+=mark["cpu"]
        count["peak_mib"]=max(count["peak_mib"],mark["rss_mib"])
        count["blocks"]+=1
        baseline=b["rows"][0]
        expected_exams=[(e,t) for e in CUTS for t in (range(3) if pos==4 and e==96 else (task,))]
        for i,(r,g,arm) in enumerate(zip(b["rows"],genomes(),ARMS,strict=True)):
            cp=r["checkpoint"]
            ph=cp["phenotype"]
            assert r["start"]==starts[i] and r["end"]==digest(cp)
            starts[i]=r["end"]
            assert digest(cp["genome"])==digest(g.to_dict()) and cp["birth_seed"]==c.birth()
            assert cp["expressed"]==decode(g).__dict__ and ph["pending"] is None
            assert ph["member"]["age"]==(96*(pos+1) if arm.plastic else 0)
            assert ph["member"]["seen"]==ph["member"]["age"]*40 and r["peak"]<=64 and r["cold"]<=1
            assert len(r["practice"])==64
            if not arm.plastic:
                assert starts[i]==natal[i] and not r["menus"]
            refph=baseline["checkpoint"]["phenotype"]
            for k,comparison in (("cuerpo",ph!=refph),("practica",r["practice"]!=baseline["practice"]),
                                 ("examen",r["exams"]!=baseline["exams"])):
                if comparison:
                    divs[i][k].append(pos)
            if i==SHAM:
                assert ph==refph and r["menus"]==baseline["menus"] and r["events"]==baseline["events"]
                assert r["practice"]==baseline["practice"] and r["exams"]==baseline["exams"]
            events[i].update(r["events"])
            legal=r["menus"]
            assert len(legal)==r["events"].get("legal",0)
            assert all((e[2]=="reactivar")==(e[3]>decode(g).margin) for e in legal)
            if i==0:
                menus["legal"]+=len(legal)
                menus["wakes"]+=sum(e[2]=="reactivar" for e in legal)
                for x in DOSES:
                    menus[str(x)]+=sum((e[3]>20**x)!=(e[2]=="reactivar") for e in legal)
            count["states"]+=1
            count["practice"]+=96
            count["plastic_practice"]+=96*arm.plastic
            assert len(r["exams"])==2
            for deck,exams in enumerate(r["exams"]):
                assert [(x["cut"],x["task"]) for x in exams]==expected_exams
                scores=[]
                for x in exams:
                    margins=np.asarray(x["margins"])
                    assert margins.shape==(16,) and x["n"]==16 and len(x["action_sha"])==64
                    pts=(np.sign(margins)+1)*50
                    assert x["score"]==pts.mean() and x["seats"]==[pts[seat::2].mean() for seat in (0,1)]
                    assert x["wins"]==sum(margins>0) and x["ties"]==sum(margins==0)
                    if x["task"]==task:
                        scores.append(pts.mean())
                    if pos==4 and x["cut"]==96:
                        finals[i,deck,x["task"]]=pts.mean()
                    count["exam_games"]+=16
                integrals[i,deck,pos]=np.dot(np.add(scores[1:],scores[:-1]),np.diff(CUTS))/192.
    assert summary["chain"]==previous
    neutral=summary["neutral"]
    assert (menus["legal"],menus["wakes"])==(neutral["legal"],neutral["wakes"])
    assert neutral["menus_changed"]=={str(x):menus[str(x)] for x in DOSES}
    for i,row in enumerate(summary["rows"]):
        assert dict(events[i])==row["events"] and divs[i]==row["divergence"]
        for d in (0,1):
            y=integrals[i,d]
            visits=[[v for v,t in zip(y,c.tasks(),strict=True) if t==q] for q in range(3)]
            tasks=[np.mean(v) for v in visits]
            ret=np.mean([v for q,v in enumerate(finals[i,d]) if q!=c.tasks()[-1]])
            features=tasks+[v[0] for v in visits]+[v[1] for v in visits[:2]]+[y.mean(),np.mean(tasks),ret,finals[i,d].mean()]
            np.testing.assert_allclose(features,row["metrics"][d],rtol=0,atol=1e-10)
    count["scout_steps"]=8*(count["practice"]+count["exam_games"])
    return c.panel,dict(count)


def keys_for(c,nactions,nbirth):
    keys={c.birth(i) for i in range(nbirth)}
    for stream,task in enumerate(c.tasks()):
        for kind in ("juego","observacion"):
            move0=practice_tickets(c.space("mapa",0),c.space("accion",0),stream,task,kind)
            for m in range(2):
                for x,y in zip(move0,practice_tickets(c.space("mapa",m),c.space("accion",0),stream,task,kind),strict=True):
                    assert (x.actor,x.rival,x.seat)==(y.actor,y.rival,y.seat)
                    keys.add(y.world)
            for a in range(nactions):
                for x,y in zip(move0,practice_tickets(c.space("mapa",0),c.space("accion",a),stream,task,kind),strict=True):
                    assert x.world==y.world and x.seat==y.seat
                    keys.update((y.actor,y.rival))
            for d,e in product((0,1),CUTS):
                for t in (range(3) if stream==4 and e==96 else (task,)):
                    for p,s in product(range(8),range(2)):
                        v=ticket(c.space("examen",d),0,("examen",kind,stream,e,t),p,s)
                        keys.update((v.world,v.actor,v.rival))
    expected=nbirth+5*2*48*(2+4*nactions)+47*2*2*8*5
    assert len(keys)==expected
    return keys


def audit_partitions():
    from auditoria_r1 import address_keys
    from diseno_r1 import STAGES, canonical
    seen=set()
    for stage,p,r,rep in product(STAGES,(0,1),RUNS,range(4)):
        seen.update(address_keys(canonical(stage,p,r,rep,"morpho")))
    historical1=len(seen)
    for panel,reps in R2_PANELS.items():
        for r,b in product(RUNS,range(reps)):
            seen.update(keys_for(Cell(panel,r,b,0,0,0),2,2))
    sizes=dict(R1=historical1,R2=len(seen)-historical1)
    for panel,reps in PANELS.items():
        before=len(seen)
        for r,b in product(RUNS,range(reps)):
            addr=keys_for(Trial(panel,r,b,0,0,0),3,1)
            assert addr.isdisjoint(seen)
            seen.update(addr)
        sizes[panel]=len(seen)-before
    return sizes


def measures(panel):
    grouped={}
    for c in trials(panel):
        report=load_json(c.home()/"resumen.json")
        values=np.array([[np.mean([decks[0][i],decks[1][i]]) for i in range(len(METRICS))]
                         for decks in (row["metrics"] for row in report["rows"])])
        grouped.setdefault((c.run,c.rep),[]).append(values)
    return np.asarray([np.mean(grouped[k],axis=0) for k in sorted(grouped)])


def audit_stats():
    choice=load_json(OUT/"eleccion.json")
    result=load_json(OUT/"resultado.json")
    dev=measures("desarrollo")
    cross=[measures(p) for p in CONFIRM]
    blocks=np.concatenate(cross)
    assert np.allclose(dev,choice["blocks"]) and np.allclose(blocks,result["blocks"])
    area,ret,terminal=(METRICS.index(k) for k in ("global","retencion","terminal"))
    for i,arm in enumerate(ARMS):
        x=blocks[:,i,area]-blocks[:,0,area]
        stats=result["curves"][arm.name]
        assert np.isclose(x.mean(),stats["delta"]["mean"])
        se=x.std(ddof=1)/np.sqrt(len(x))
        spread=student.ppf(1-.05/16,len(x)-1)*se
        np.testing.assert_allclose(stats["simultaneous"]["ci"],[x.mean()-spread,x.mean()+spread],atol=1e-11)
    for gene in LOCI:
        chosen=choice["choice"][gene]
        f=result["focal"][gene]
        options=[i for i,a in enumerate(ARMS) if a.gene==gene and abs(a.dose)==.5]
        selected=sorted(options,key=lambda i:-abs((dev[:,i,area]-dev[:,0,area]).mean()))[0]
        assert f["index"]==chosen["index"]==selected
        effect=blocks[:,selected,area]-blocks[:,0,area]
        n=len(effect)
        halfwidth=student.ppf(1-.05/4,n-1)*effect.std(ddof=1)/np.sqrt(n)
        np.testing.assert_allclose(f["observed"]["ci"],[effect.mean()-halfwidth,effect.mean()+halfwidth],atol=1e-10)
        direction=chosen["direction"]
        scores=[float((1 if direction*x>0 else 0) if abs(x)>1e-12 else .5) for x in effect]
        if direction:
            assert f["budget"]["bloque"]["accuracy"]==np.mean(scores)
        assert f["calibrator"]==all(f["checks"].values())
        assert f["improvement"]==(f["calibrator"] and all(f["improvement_checks"].values()))
    def expected_pair(train,tag,method):
        t=np.random.default_rng(key("desempate",tag)).permutation(len(CANDIDATES))
        target=area if method=="curva" else terminal
        order=sorted(CANDIDATES,key=lambda i:(max(0,40-train[i,ret]),-train[i,target],t[i]))
        return order[:2]
    def check(train,test,tag,data):
        for method in ("curva","terminal"):
            picked=expected_pair(train,tag,method)
            assert data[method]["parents"]==[ARMS[i].name for i in picked]
            assert np.isclose(data[method]["area"],test[picked,area].mean())
    a,b=cross
    check(a.mean(0),b.mean(0),"a",result["selection"]["full"][0])
    check(b.mean(0),a.mean(0),"b",result["selection"]["full"][1])
    for j,(x,y) in enumerate(zip(a,b,strict=True)):
        check(x,y,("a",j),result["selection"]["matched"][j][0])
        check(y,x,("b",j),result["selection"]["matched"][j][1])
    return dict(independent_blocks=len(blocks),pairs_verified=4+4*len(a),doses_verified=len(CANDIDATES)-1)


def inheritance_check():
    """Control de implementación de la transmisión de los nueve vectores ya ensayados."""
    from banks80 import grid_game, view
    from simular_arena import stimuli
    source=Trial("desarrollo",0,0,0,0,0).home()/"b4.json.gz"
    parents=read_group(source)["rows"]
    fresh=Trial("control_transmision",0,0,0,0,0)
    tickets,cues,_=stimuli(fresh.space("mapa",0),fresh.space("accion",0),0,0)
    cue=tuple(cues[0])
    checked=[]
    for i in CANDIDATES:
        parent=Child.rehydrate(parents[i]["checkpoint"])
        child=descendiente(parent,fresh.birth())
        twin=nacer(genomes()[i],fresh.birth())
        assert parent.member.age==480 and child.member.age==child.member.seen==0
        assert not child.member.memory and not child.cards.rows and not child.member.body.heads[0].cold
        assert child.genome.genome_hash==parent.genome.genome_hash==twin.genome.genome_hash
        assert child.genome.parent_ids==(parent.genome.genome_id,) and child.genome.generation==parent.genome.generation+1
        assert decode(child.genome)==decode(twin.genome) and digest(child.snapshot())==digest(twin.snapshot())
        for ch in (child,twin):
            ch.begin_cue(cue)
        traces,_,tapes=grid_game(tickets[0],cue,0,[view(ch,cue) for ch in (child,twin)])
        assert np.array_equal(tapes[0],tapes[1])
        for ch,tr in zip((child,twin),traces,strict=True):
            ch.finish(tr)
        assert digest(child.snapshot())==digest(twin.snapshot())
        checked.append(dict(arm=ARMS[i].name,genotype=child.genome.genome_hash,parent_age=480,
                            child_first_update=digest(child.snapshot()),expressed=decode(child.genome).__dict__))
    return dict(source=sha(source),matched=checked,extra_games=2*len(checked))


def audit(workers):
    registry=register()
    assess(registry)
    chosen=load_json(OUT/"eleccion.json")
    assert chosen["seal"]==sha(OUT/"desarrollo_sellado.json") and chosen["mechanisms"]==sha(OUT/"mecanismos.json")
    result=load_json(OUT/"resultado.json")
    assert result["frozen"]==sha(OUT/"eleccion.json")
    counts={p:Counter() for p in PANELS}
    work=[]
    for p in PANELS:
        cells=trials(p)
        seal=load_json(OUT/(p+"_sellado.json"))
        expected=chosen["mechanisms"] if p=="desarrollo" else result["frozen"]
        assert seal["registry"]==expected
        assert seal["files"]=={str((c.home()/"resumen.json").relative_to(OUT)):sha(c.home()/"resumen.json") for c in cells}
        if p in CONFIRM:
            assert sha(OUT/(p+"_sellado.json"))==result["panels"][p]
        work.extend(cells)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for p,tally in pool.map(audit_trial,work,chunksize=4):
            peak=max(counts[p]["peak_mib"],tally.pop("peak_mib"))
            counts[p].update(tally)
            counts[p]["peak_mib"]=peak
    for p,c in counts.items():
        assert c["lives"]==len(trials(p))*len(ARMS)
        assert (c["states"],c["practice"],c["exam_games"])==tuple(c["lives"]*n for n in (5,480,1504))
    partitions=audit_partitions()
    analysis=audit_stats()
    replay=[]
    for p in PANELS:
        cell=Trial(p,0,1,1,2,1)
        prev=read_group(cell.home()/"b3.json.gz")
        children=[ObservedChild.rehydrate(r["checkpoint"]) for r in prev["rows"]]
        again=block(cell,4,children)
        assert digest(again)==digest(read_group(cell.home()/"b4.json.gz"))
        replay.append(dict(panel=p,slots=len(children),block=4,state=digest(again)))
    commit(OUT/"auditoria.json",dict(result=sha(OUT/"resultado.json"),counts=counts,partitions=partitions,
           replay=replay,statistics=analysis,transmission=inheritance_check(),verified=True))
    print("Auditoría ·",sum(c["states"] for c in counts.values()),"estados físicos",flush=True)
