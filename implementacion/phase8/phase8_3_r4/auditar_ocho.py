"""Reconstrucción de los expedientes sin usar las decisiones ni las áreas del analizador."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
from scipy.stats import t as student
from auditar_progreso import check_tape, inventory
from banks80 import view
from base72 import digest,load_json,sha
from design_r2 import read_group
from diseno81 import commit
from juegos import cue_for,interactions
from vida81 import exams_inputs
from vidas_progreso import simulate as r3_native, trace_bytes
from analisis_ocho import PRIMARY,SECONDARY,READINGS
from diseno_ocho import ARMS,CUTS,HERE,METHODS,N,OUT,TASKS,World,express,inherit

ORIGINAL=HERE/"trazabilidad"/"lote_inicial"
from vidas_ocho import simulate


def decisions(initial,post,frozen,reread):
    short=0 if frozen<=0 else (1 if frozen>=2 else .5)
    if 0<frozen<14:
        old=[16,int(4*reread-3*frozen>0)]
    else:
        old=[4,int(frozen>=14)]
    return [[8,int(4*post-3*initial>0)],[4,short],[0,0],[0,1],[8,int(initial>0)],
            [8,int(post>0)],old,[8,0],[8,1],[4,int(frozen>0)]]


def read_tapes(w,raw):
    advantages=[]
    for key in READINGS:
        offset=6 if key in ("held","diagnostic") else 0
        tapes=raw[key]["tapes"]
        assert len(tapes)==2 and all(len(arm)==2 for arm in tapes)
        totals=[[check_tape(w,s,offset+e) for e,s in enumerate(arm)] for arm in tapes]
        assert totals==raw[key]["scores"]
        advantages.append((sum(totals[1])-sum(totals[0]))/2)
    assert len(raw["probes"])==4
    for e,pair in enumerate(raw["probes"],2):
        assert len(pair)==2
        for tape in pair:
            check_tape(w,tape,e)
    return advantages


def reconstruct_scout(w,raw,g,packet):
    for j,weight in enumerate((0,1)):
        c=express(g,w.birth(),packet,weight)
        for episode in (0,1):
            cue=cue_for(w,episode,True)
            c.begin_cue(cue)
            tr,=interactions(w,episode,[view(c,cue)],cue,True)
            assert trace_bytes(tr).hex()==raw["online"]["tapes"][j][episode]
            tr["signature"]=np.asarray(cue)
            c.finish(tr)
        assert c.member.age==2 and digest(c.sealed())==digest(raw["trained"][j])
        for e in (6,7):
            cue=cue_for(w,e,True)
            tr,=interactions(w,e,[view(c,cue)],cue,True)
            assert trace_bytes(tr).hex()==raw["held"]["tapes"][j][e-6]
        assert digest(c.sealed())==digest(raw["trained"][j])


def independent_scores(w,raw,plans):
    rows=[]
    for elapsed,row in zip(CUTS,raw["reads"],strict=True):
        assert len(row)==9
        if elapsed==0:
            assert row[0]==row[2]==row[5]==row[7] and row[1]==row[4]==row[6]==row[8]
        if elapsed<=4:
            assert row[2]==row[7] and row[4]==row[8]
        if w.arrow:
            rivals=exams_inputs(w.glyph(),0,elapsed,w.rule,"clara")[3]
        result=[]
        for exam in row:
            delta=np.array(exam["hits"])[None,:]-rivals if w.arrow else np.array(exam["margins"])
            assert delta.shape==((5,16) if w.arrow else (16,))
            score=np.mean(100*(delta>0)+50*(delta==0))
            np.testing.assert_allclose(score,exam["score"],rtol=0,atol=1e-10)
            result.append(score)
        rows.append(result)
    y=np.array(rows)
    estimates=[]
    for delay,weight in plans:
        index=({0:0,1:1} if delay==0 else {0:2,.5:3,1:4} if delay==4 else
               {0:5,1:6} if delay==8 else {0:7,1:8})[weight]
        total,tail=0.,0.
        for j,(left,right) in enumerate(zip(CUTS[:-1],CUTS[1:],strict=True)):
            endpoints=y[j:j+2]
            if right<=delay:
                a,b={4:(2,4),8:(5,6),16:(7,8)}[delay]
                points=(endpoints[:,a]+endpoints[:,b])/2
            else:
                points=endpoints[:,index]
            piece=points.mean()*(right-left)
            total+=piece
            if left>=16:
                tail+=piece
        estimates.append([total/96,y[-1,index],tail/80])
        frozen,lost={0:(0,0),4:(4,0),8:(4,2),16:(8,4)}[delay]
        assert raw["end"][index]["phenotype"]["member"]["age"]+frozen+lost==96
    return estimates


def review(w,g,packet,raw,count,replay):
    assert raw["world"]==w.address() and raw["birth"]==w.birth()
    returns=read_tapes(w,raw)
    plans=decisions(*returns[:4])
    assert raw["selection_at_8"]==plans[0][1] and plans==[raw["decisions"][a] for a in ARMS]
    assert [x["phenotype"]["member"]["age"] for x in raw["end"]]==[96,96,92,92,92,90,90,84,84]
    for weight,start,end in zip((0,1,0,.5,1,0,1,0,1),raw["start"],raw["end"],strict=True):
        assert digest(express(g,w.birth(),packet,weight).sealed())==start
        assert end["birth_seed"]==w.birth() and digest(end["genome"])==digest(g.to_dict())
        assert end["phenotype"]["pending"] is None
    reconstruct_scout(w,raw,g,packet)
    vals=independent_scores(w,raw,plans)
    if replay:
        assert digest(simulate(w,g,packet))==digest(raw)
        prev=r3_native(w,g,packet)
        assert prev["before"]==raw["frozen"] and prev["after"]==raw["reread"]
        for key in ("start","end","tapes"):
            assert digest(prev[key])==digest([raw[key][i] for i in (0,1,2,3,4,7,8)])
        assert list(prev["decisions"]["adaptativa"])==plans[6] and list(prev["decisions"]["r2"])==plans[1]
        count["full_replays"]+=1
    count["contexts"]+=1
    count["lives"]+=len(raw["end"])
    count["logical"]+=len(plans)
    count["updates"]+=sum(x["phenotype"]["member"]["age"] for x in raw["end"])
    count["frozen"]+=sum(len(arm) for key in ("held","frozen","reread") for arm in raw[key]["tapes"])
    count["diagnostic_games"]+=sum(len(arm) for arm in raw["diagnostic"]["tapes"])
    count["exams"]+=sum(len(row)*16 for row in raw["reads"])
    return vals,dict(decisions=plans,returns=returns,areas=[v[0] for v in vals])


def compare_original(path, current, count):
    source=ORIGINAL/path.relative_to(OUT)
    assert load_json(source.with_suffix("").with_suffix(".recibo.json"))["sha"]==sha(source)
    original=read_group(source)
    for old,corrected in zip(original["trained"],current["trained"],strict=True):
        cards=old["phenotype"]["cards"]
        fixed=corrected["phenotype"]["cards"]["rows"]
        count["snapshots_corrected"]+=int(cards["rows"]!=fixed)
        cards["rows"]=fixed
    assert original==current
    count["paired_batches"]+=1


def lot(job):
    p,m,stamp=job
    folder=OUT/"vidas"/f"l{p:02d}"/m
    summary=load_json(folder/"resumen.json")
    assert summary["source"]==stamp
    cases,details=[],[]
    count=Counter()
    expected=list(product(range(2),range(4)))
    assert [(row["side"],row["rep"]) for row in summary["cases"]]==expected
    for row in summary["cases"]:
        side,rep=row["side"],row["rep"]
        g,parent,packet=inherit(p,m,side)
        meta=dict(pod=p,regime=m,side=side,rep=rep,registry=stamp,parent=digest(parent),
                  genome=g.to_dict(),packet=packet.hex())
        assert len(packet)==128 and all(digest(v)==digest(row[k]) for k,v in meta.items())
        chain=None
        worlds,observed=[],[]
        for task in TASKS:
            w=World(p,side,rep,task)
            prefix=f"s{side}m{rep}_{task}"
            path=folder/(prefix+".json.gz")
            receipt=load_json(folder/(prefix+".recibo.json"))
            assert (receipt["contract"],receipt["previous"],receipt["sha"])==(digest(meta),chain,sha(path))
            chain=receipt["sha"]
            count["cpu_s"]+=receipt["cpu"]
            count["peak_mib"]=max(count["peak_mib"],receipt["peak_mib"])
            raw=read_group(path)
            compare_original(path,raw,count)
            values,info=review(w,g,packet,raw,count,p==side==rep==0 and m==METHODS[0])
            worlds.append(values)
            observed.append(info)
        assert chain==row["chain"]
        cases.append(worlds)
        details.append(observed)
    return count,np.mean(cases,axis=0),details


def audit(stamp,workers):
    from diseno_progreso import World as OldWorld, CUTS as old_cuts
    from design_short import World as ShortWorld, CUTS as short_cuts, TASKS as short_tasks
    r=load_json(OUT/"resultados.json")
    assert r["source"]==stamp
    first=load_json(ORIGINAL/"resultados.json")
    assert first["source"]==sha(ORIGINAL/"registro.json")
    assert {k:v for k,v in first.items() if k!="source"}=={k:v for k,v in r.items() if k!="source"}
    old=load_json(ORIGINAL/"registro.json")
    new=load_json(OUT/"registro.json")
    assert {k:v for k,v in old.items() if k!="sources"}=={k:v for k,v in new.items() if k!="sources"}
    assert {k for k in new["sources"] if new["sources"][k]!=old["sources"][k]}=={"vidas_ocho.py"}
    assert sha(HERE/"trazabilidad"/"vidas_ocho_original.py")==old["sources"]["vidas_ocho.py"]
    total=Counter()
    jobs=[(p,m,stamp) for p,m in product(range(N),METHODS)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for (p,m,_),(count,vals,info) in zip(jobs,pool.map(lot,jobs),strict=True):
            j=METHODS.index(m)
            np.testing.assert_allclose(vals,r["units"][p][j],atol=1e-10,rtol=0)
            for actual,expected in zip(info,r["detail"][p][j],strict=True):
                for a,b in zip(actual,expected,strict=True):
                    assert a["decisions"]==b["decisions"] and a["returns"]==b["returns"]
                    np.testing.assert_allclose(a["areas"],b["areas"],atol=1e-10,rtol=0)
            for key,v in count.items():
                total[key]=max(total[key],v) if key=="peak_mib" else total[key]+v
    x=np.array(r["units"]).mean(1)[:,:,:,0]
    for family in (PRIMARY,SECONDARY):
        for key,t,ref,kind in family:
            z=x[:,t,0]-x[:,t,ARMS.index(ref)]
            half=student.isf(.025/len(family),N-1)*z.std(ddof=1)/np.sqrt(N)
            v=r["effects"][key]
            np.testing.assert_allclose(v["values"],z,atol=1e-10,rtol=0)
            np.testing.assert_allclose(v["ci"],[z.mean()-half,z.mean()+half],atol=1e-10,rtol=0)
            threshold=min(z.mean()-half,z[:8].mean(),z[8:].mean())
            passed=threshold>-5 if kind=="ni" else threshold>0 and z.mean()>=2
            assert bool(passed)==v["passed"]
    passed=all(r["effects"][key]["passed"] for key,*_ in PRIMARY)
    assert r["passed"]==passed and r["selected"]==("r4" if passed else "r2")
    assert (total["contexts"],total["paired_batches"],total["full_replays"])==(3072,3072,8)
    counts,news=inventory(World,TASKS,CUTS,8)
    for oldworld,tasks,cuts,support in ((OldWorld,TASKS,old_cuts,6),(ShortWorld,short_tasks,short_cuts,8)):
        _,prior=inventory(oldworld,tasks,cuts,support)
        assert news.isdisjoint(prior)
    commit(OUT/"auditoria.json",dict(source=sha(OUT/"resultados.json"),verified=True,cost=total,
           seeds=counts,unique=len(news),disjoint_from=["8.3-R2","8.3-R3"]))
    print("Auditoría R4 ·",total["contexts"],"vidas emparejadas, sondeos reconstruidos y 8 reproducciones",flush=True)
