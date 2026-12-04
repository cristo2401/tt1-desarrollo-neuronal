"""Verificación independiente de selección, estados físicos, jueces y contrincantes."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations, product
import numpy as np
from scipy.stats import t
from arena72 import freeze, referee, ticket
from base72 import digest, load_json, sha
from birth80 import Child, MARGIN, RATE, decode
from design_r2 import read_group
from design82 import (CUTS,DONOR,EXTERIOR,FIELDS,METHODS,N,NODES,OUT,PREV,PROBES,ROUNDS,SIZE,SPECIAL,
                      VERSION,World,founding_bank,genesis,home,key,outside_home,rng,TypedGenome)
from diseno81 import commit
from evolucion81 import reflect
from judge82 import ANCHORS, BASES, baseline, cross_side
from league82 import frozen, verify_seal
from motor82 import Unit,births,deck,life_block
from retorno_r4 import NoWake


def record(folder, tag, contract, previous, costs):
    mark=load_json(folder/(tag+".recibo.json"))
    raw=folder/(tag+".json.gz")
    assert (mark["contract"],mark["previous"],mark["sha"])==(contract,previous,sha(raw))
    costs["cpu_sec"]+=mark["cpu"]
    costs["peak_mib"]=max(costs["peak_mib"],mark["peak_mib"])
    return read_group(raw),mark["sha"]


def read_units(summary, channels):
    units=[]
    for u, rivals in zip(summary["units"],channels,strict=True):
        assert u["opponents"]==[[v["id"],v["sha"]] for v in rivals]
        units.append(Unit(World(**u["world"]),[TypedGenome.from_dict(g) for g in u["genes"]],u["modes"],rivals))
    return units


def verify_life(job):
    pod,method,g,judging,stage=job
    from judge82 import public_set
    from league82 import adversaries
    from diseno81 import alleles
    from birth80 import genome_for
    folder=(outside_home if judging else home)(pod,method,g)
    s=load_json(folder/"resumen.json")
    channels=([public_set(rep) for side,rep in product((0,1),range(2))] if judging else
              [adversaries(pod,method,g,side)[0] for side,rep in product((0,1),range(4))])
    units=read_units(s,channels)
    assert len(units)==(4 if judging else 8)
    for i,u in enumerate(units):
        side,rep=divmod(i,2 if judging else 4)
        world=("juez_publico" if judging else "donante_independiente" if method==DONOR else "seleccion")
        assert u.world==World(world,pod,0 if judging else g,side,rep)
        if method=="anclas":
            expected=[alleles(genome_for("fundador"),-1. if k=="lenta" else 0.,0.,f"82/ancla/{pod}/{side}/{k}",1,"CONTROL").to_dict() for k in ANCHORS]
            assert u.modes==["plastico","plastico","congelado","plastico"]
        else:
            expected=([x.to_dict() for x in genesis(pod,side,method)] if g==0 else
                      load_json(home(pod,method,g-1)/"seleccion.json")["sides"][side]["offspring"])
            assert u.modes==["apagado" if method=="sin_reactivar" else "plastico"]*SIZE
        assert digest(expected)==digest([x.to_dict() for x in u.genes])
    length=len(s["rows"])
    count=Counter(groups=1,lives=length,plastic=sum(m!="congelado" for u in units for m in u.modes))
    ancestors=births(units)
    starts=[digest(ch.sealed()) for group in ancestors for ch in group]
    original=starts.copy()
    genes=[x for u in units for x in u.genes]
    modes=[m for u in units for m in u.modes]
    sides=[u for u in units for _ in u.genes]
    previous=None
    visits=np.array([u.world.visits() for u in sides])
    y=np.empty((length,5,len(CUTS)))
    terminal=np.empty((length,3))
    native_replay=pod==0 and method=="reciente" and g==0
    expected_source=stage if judging else sha(folder/"plan.json")
    assert s["source"]==expected_source and s["contract"]==digest([expected_source,s["units"]])
    for pos in range(5):
        raw,previous=record(folder,f"b{pos}",s["contract"],previous,count)
        assert raw["pos"]==pos and raw["rivals"]==[u.rivals[u.world.visits()[pos]]["sha"] for u in units]
        assert len(raw["rows"])==length
        if native_replay and pos==0:
            assert digest(life_block(units,births(units),0))==digest(raw)
            count["full_replays"]+=1
        witnesses=np.array([np.frombuffer(bytes.fromhex(v),np.uint8) for v in raw["witness"]["tapes"]])
        batch=[deck(u.world.address(),"practica/juego",pos,-1,u.world.visits()[pos],48)[0] for u in sides]
        assert np.array_equal(referee(witnesses,batch),raw["witness"]["margins"])
        count["arbitrated"]+=len(witnesses)
        for j,r in enumerate(raw["rows"]):
            cp=r["checkpoint"]
            assert cp["birth_seed"]==sides[j].world.birth() and digest(cp["genome"])==digest(genes[j].to_dict())
            assert cp["expressed"]==decode(genes[j]).__dict__ and cp["phenotype"]["pending"] is None
            assert r["start"]==starts[j] and r["end"]==digest(cp) and len(r["tape"])==64
            starts[j]=r["end"]
            assert cp["phenotype"]["member"]["age"]==(pos+1)*96*int(modes[j]!="congelado")
            if modes[j]=="congelado":
                assert starts[j]==original[j] and not r["events"]
            if modes[j]=="apagado":
                assert r["events"].get("reactivar",0)==0
            heads=cp["phenotype"]["member"]["body"]
            assert len(heads)==2 and r["archive"] in (0,1)
            assert all(len(h["cold"])==r["archive"] and 1<=len(h["live"])<=2 for h in heads)
            # Contamos sólo los coeficientes de las cabezas. La memoria y el router se registran aparte en el checkpoint.
            active=sum(len(h["common"])*2 for h in heads)
            resident=sum(len(h["common"])+sum(len(v) for v in h["live"].values()) for h in heads)
            stored=resident+sum(len(h["common"])*len(h["cold"]) for h in heads)
            assert active==32 and 32<=resident<=48 and resident<=stored<=64
            count["peak_stored_head_weights"]=max(count["peak_stored_head_weights"],stored)
            count["resident_head_weights_sum"]+=resident
            count["stored_head_weights_sum"]+=stored
            count["active_head_weights_sum"]+=active
            count["legal"]+=r["events"].get("legal",0)
            count["wakes"]+=r["events"].get("reactivar",0)
            count["states_with_archive"]+=int(r["archive"]>0)
            count["practice"]+=96
            count["states"]+=1
        for exam in raw["exams"]:
            cut=exam["cut"]
            margins=np.asarray([r["margins"] for r in exam["records"]])
            assert margins.shape==(length,16) and all(len(r["action_sha"])==64 for r in exam["records"])
            scores=((margins>0)+.5*(margins==0)).mean(1)*100
            roles=np.repeat(exam["roles"],[len(u.genes) for u in units])
            match=(roles==visits[:,pos])
            y[match,pos,CUTS.index(cut)]=scores[match]
            if pos==4 and cut==96:
                terminal[np.arange(length),roles]=scores
            count["exam"]+=margins.size
        if method=="anclas":
            for j in range(0,length,len(ANCHORS)):
                a,b=(raw["rows"][j+k] for k in (0,3))
                assert a["checkpoint"]["phenotype"]==b["checkpoint"]["phenotype"] and a["tape"]==b["tape"] and a["events"]==b["events"]
                assert all(e["records"][j]==e["records"][j+3] for e in raw["exams"])
        count["scouts"]+=len(units)*(96+16*len(raw["exams"]))
    assert previous==s["chain"] and s["fields"]==list(FIELDS)
    integral=lambda x,steps: ((x[...,1:]+x[...,:-1]) @ np.diff(steps))/(2*steps[-1])
    areas=integral(y,CUTS)
    skill=np.column_stack([np.sum(areas*(visits==i),axis=1)/np.sum(visits==i,axis=1) for i in range(3)])
    mask=(y[:,:3,1:]>=60)&(y[:,:3,:-1]>=60)
    times=np.where(mask.any(2),np.asarray(CUTS)[1:][mask.argmax(2)],96)
    retention=(terminal.sum(1)-terminal[np.arange(length),visits[:,-1]])/2
    values=np.column_stack([skill.mean(1),areas.mean(1),y[:,0,0],integral(y[:,:,:3],CUTS[:3]).mean(1),
                            terminal.mean(1),retention,times.mean(1),100*mask.any(2).mean(1),skill.min(1)])
    np.testing.assert_allclose(values,[r["metrics"] for r in s["rows"]],atol=1e-10,rtol=0)
    np.testing.assert_allclose(skill,[r["by_rival"] for r in s["rows"]],atol=1e-10,rtol=0)
    if judging:
        judge=load_json(folder/"juicio.json")
        assert judge["lives"]==sha(folder/"resumen.json") and len(judge["gap"])==(9 if g==ROUNDS else 0)
        for j,e in enumerate(judge["gap"]):
            opponents=[(adversaries(pod,method,g,u.world.side)[0][j]["id"] if j<3 else "juez/"+EXTERIOR[j-3]) for u in units]
            assert opponents==e["opponents"]
            assert len(e["records"])==length and all(len(r["margins"])==16 for r in e["records"])
            count["exam"]+=length*16
            count["scouts"]+=len(units)*16
    else:
        scored=load_json(folder/"seleccion.json")
        selection=load_json(folder/"plan.json")
        assert selection["stamp"]==stage and scored["lives"]==sha(folder/"resumen.json") and scored["design"]==expected_source
        per_side=values.reshape(2,4,SIZE,len(FIELDS)).mean(1)
        for side,row in enumerate(scored["sides"]):
            np.testing.assert_allclose(per_side[side],row["scores"],atol=1e-10)
            curr=[TypedGenome.from_dict(v) for v in selection["participants"][side]]
            src="externa" if method==DONOR else "local"
            tie=rng("empate",pod,side,src,g).permutation(SIZE)
            if method=="por_tasa":
                order=sorted(range(SIZE),key=lambda i:(curr[i].values[RATE],tie[i]))
            else:
                order=sorted(range(SIZE),key=lambda i:(max(0.,40-per_side[side,i,5]),-per_side[side,i,1],tie[i]))
            assert row["ranking"]==order and row["parents"]==order[:2]
            assert all(digest(v["model"])==v["sha"] for v in row["views"])
            actual=raw["rows"][side*4*SIZE:side*4*SIZE+SIZE]
            for i,z in enumerate(actual):
                assert digest(freeze(Child.rehydrate(z["checkpoint"]).member))==row["views"][i]["sha"]
            assignment=rng("hijos",pod,side,src,g).permutation(SIZE)
            p_order=rng("orden_parental",pod,side,src,g).permutation(SIZE)
            ordered=sorted(order[:2],key=lambda idx:p_order[idx])
            for i,(child,link) in enumerate(zip(row["offspring"],row["links"],strict=True)):
                draw=int(assignment[i])
                parent=ordered[draw%2]
                ch=TypedGenome.from_dict(child)
                assert (link["parent"],link["raw_draw"])==(parent,draw) and link["checkpoint"]==actual[parent]["end"]
                assert ch.parent_ids==(curr[parent].genome_id,) and ch.generation==curr[parent].generation+1
                assert link["inherited"]==curr[parent].genome_hash
                noise=rng("innovacion",pod,side,src,g,draw).normal(0,[.3,.45])
                expected=[reflect(curr[parent].values[k]+d) if draw>=2 and method!="tasa_fija" else curr[parent].values[k]
                          for k,d in zip((RATE,MARGIN),noise,strict=True)]
                assert expected==[ch.values[RATE],ch.values[MARGIN]]
                assert all(x==0 for j,x in enumerate(ch.values) if j not in (RATE,MARGIN))
                count["births"]+=1
        snapshots=[v for side in scored["sides"] for v in side["views"]]
        count["probes"]+=check_profiles(scored["profiles"],snapshots)
    return ("juez" if judging else "fuente" if method==DONOR else "evolucion"),method,dict(count)


def check_profiles(raw,entries):
    count=0
    for kind,n in (("ajuste",32),("control",64)):
        m=np.asarray(raw[kind])
        assert m.shape==(3,len(entries),n)
        p=100*((m>0)+.5*(m==0)).mean(2).T
        np.testing.assert_allclose([v[kind] for v in entries],p)
        count+=m.size
    return count


def feedback():
    from design82 import judges
    links=Counter()
    external={digest(model) for model in judges().values()}
    assert len(external)==len(EXTERIOR) and all(digest(op) not in external for op in (*PROBES,SPECIAL))
    for pod in range(N):
        bank=load_json(OUT/"fundadores"/f"l{pod:02d}.json")
        check_profiles(bank["profiles"],sum(bank["views"],[]))
        for side in (0,1):
            assert [(x["id"],x["sha"]) for x in bank["views"][side]]==[(x["id"],x["sha"]) for x in founding_bank(pod,side)]
        for g in range(ROUNDS):
            info={m:load_json(home(pod,m,g)/"seleccion.json") for m in (*METHODS,DONOR)}
            plans={m:load_json(home(pod,m,g)/"plan.json") for m in (*METHODS,DONOR)}
            prev={m:load_json(home(pod,m,g-1)/"seleccion.json") for m in (*METHODS,DONOR)} if g else {}
            for m,p in plans.items():
                for side in (0,1):
                    rivals=p["rivals"][side]
                    assert all(v["sha"] not in external for v in rivals)
                    other=1-side
                    assert rivals[2]["id"]==SPECIAL and all(z["side"]==other and z["pod"]==pod for z in rivals[:2])
                    assert all(z["generation"]<g for z in rivals[:2])
                    parents=([v.to_dict() for v in genesis(pod,side,m)] if g==0 else prev[m]["sides"][side]["offspring"])
                    assert digest(p["participants"][side])==digest(parents)
                    initial=bank["views"][other]
                    if g==0 or m=="fijo":
                        assert [z["id"] for z in rivals[:2]]==[z["id"] for z in initial]
                        continue
                    def selected(ant):
                        q=ant["sides"][other]
                        return [q["views"][i] for i in q["parents"]]
                    if m=="donante":
                        tar=selected(prev["reciente"])
                        pool=prev[DONOR]["sides"][other]["views"]
                        distance=lambda a,b:np.abs(np.array(a["ajuste"])-b["ajuste"]).mean()
                        idx=min(permutations(range(SIZE),2),key=lambda pair:(sum(distance(x,pool[y]) for x,y in zip(tar,pair,strict=True)),pair))
                        assert [z["id"] for z in rivals[:2]]==[pool[i]["id"] for i in idx]
                        check=[abs(np.mean(x["control"])-np.mean(pool[y]["control"])) for x,y in zip(tar,idx,strict=True)]
                        np.testing.assert_allclose(check,p["schedules"][side]["check_strength"])
                        links["donor_slots"]+=2
                    elif m in ("liga","diversa"):
                        cur=selected(prev[m])[0]
                        archive=list(initial)
                        for tgen in range(g-1):
                            archive+=selected(load_json(home(pod,m,tgen)/"seleccion.json"))
                        choice=key("archivo",pod,g,other)%len(archive) if m=="liga" else max(range(len(archive)),key=lambda i:np.abs(np.array(cur["ajuste"])-archive[i]["ajuste"]).mean())
                        assert [v["id"] for v in rivals[:2]]==[cur["id"],archive[choice]["id"]]
                        links["historical_slots"]+=1
                    else:
                        assert [v["id"] for v in rivals[:2]]==[v["id"] for v in selected(prev[m])]
                        if m=="reciente":
                            links["reciprocal_slots"]+=2
            if g==0:
                for m in ("fijo","liga","diversa","donante","por_tasa"):
                    for side in (0,1):
                        assert info[m]["sides"][side]["scores"]==info["reciente"]["sides"][side]["scores"]
    return dict(links)


def ticket_keys(batch):
    keys=[]
    for left,right in zip(batch[::2],batch[1::2],strict=True):
        assert (left.seat,right.seat)==(0,1) and left.world==right.world
        keys.extend((left.world,left.actor,left.rival,right.actor,right.rival))
    assert len(set(keys))==len(keys)
    return keys


def numeric_seeds():
    seen=set()
    counts=Counter()
    def add(stage, keys):
        assert len(set(keys))==len(keys) and seen.isdisjoint(keys), (stage,"colisión en mapas o azar")
        seen.update(keys)
        counts[stage]+=len(keys)
    for stage in ("seleccion","donante_independiente","juez_publico"):
        judging=stage=="juez_publico"
        for pod,g,side,rep in product(range(N),range(1 if judging else ROUNDS),range(2),range(2 if judging else 4)):
            w=World(stage,pod,g,side,rep)
            keys=[w.birth()]
            for pos,role in enumerate(w.visits()):
                for channel in ("juego","observacion"):
                    keys.extend(ticket_keys(deck(w.address(),"practica/"+channel,pos,-1,role,48)))
                    for cut in CUTS:
                        for test_role in range(3) if (pos,cut)==(4,96) else (role,):
                            keys.extend(ticket_keys(deck(w.address(),"examen/"+channel,pos,cut,test_role,8)))
            if judging:
                for channel in ("juego","observacion"):
                    keys.extend(ticket_keys(deck(w.address(),"brecha/"+channel,5,480,0,8)))
            assert len(keys)==(4641 if judging else 4561)
            add(stage,keys)
    for panel,n in (("ajuste",16),("control",32)):
        for pod,rival in product(range(N),PROBES):
            add("sonda_"+panel,ticket_keys([ticket(VERSION+"/sondas/"+panel,pod,rival,i,s)
                                             for i,s in product(range(n),(0,1))]))
    for pair,side in product(range(N//2),range(2)):
        addr=f"{VERSION}/juego_cruzado/{pair}/{side}"
        keys=ticket_keys([ticket(addr,0,"examen",i,s) for i,s in product(range(16),(0,1))])
        for who,chan in product(("adaptacion_A","adaptacion_B"),("juego","observacion")):
            keys.extend(ticket_keys(deck(addr,who+"/"+chan,0,0,0,8)))
        assert len(keys)==240
        add("cruces",keys)
    return dict(counts)


def cross_audit(job):
    pair,stage=job
    folder=OUT/"cruces"/f"p{pair:02d}"
    checked=load_json(folder/"resumen.json")
    assert (checked["pair"],checked["source"])==(pair,stage)
    count=Counter()
    previous=None
    sides=[]
    n=len(NODES)
    for side in (0,1):
        raw,previous=record(folder,f"lado{side}",stage,previous,count)
        assert (raw["pair"],raw["side"])==(pair,side) and raw["nodes"]==[list(v) for v in NODES]
        expected=[]
        for pod,s in ((pair,side),(pair+N//2,1-side)):
            ids=[]
            for method,g in NODES:
                group=load_json(home(pod,method,g)/"seleccion.json")["sides"][s]
                ids.append(group["views"][group["ranking"][0]]["id"])
            expected.append(ids)
        assert expected==raw["starting"] and len(raw["final"])==2*n*n and all(len(v)==64 for v in raw["final"])
        assert len(raw["adaptation_sha"])==64 and all(len(x)==n*n for x in raw["trained_views"])
        address=f"{VERSION}/juego_cruzado/{pair}/{side}"
        batch=[ticket(address,0,"examen",p,s) for p,s in product(range(16),(0,1))]
        scores=[]
        for phase in ("before","after"):
            games=raw[phase]
            margins=np.asarray(games["margins"])
            assert margins.shape==(n*n,len(batch)) and len(games["tapes"])==n*n
            for i in range(0,n*n,8):
                tapes=games["tapes"][i:i+8]
                plays=np.frombuffer(b"".join(bytes.fromhex(a) for a in tapes),dtype=np.uint8).reshape(len(tapes)*len(batch),-1)
                computed=referee(plays,batch*len(tapes)).reshape(len(tapes),len(batch))
                np.testing.assert_array_equal(computed,margins[i:i+8])
            scores.append((100*(margins>0).mean(1)+50*(margins==0).mean(1)).reshape(n,n))
            count["arbitrated"]+=margins.size
        sides.append(scores)
        count["duel_practice"]+=2*n*n*16
        count["scouts"]+=2*n*16
        if pair==side==0:
            assert digest(raw)==digest(cross_side(pair,side))
            count["full_replays"]+=1
    assert previous==checked["last"]
    directed=np.mean(sides,axis=0)
    return dict(count),((directed+100-directed.transpose(0,2,1))*.5).tolist()


def sum_costs(count,extra):
    for k,v in extra.items():
        if k.startswith("peak_"):
            count[k]=max(count[k],v)
        else:
            count[k]+=v


def verify_report_data(result, matrices):
    from stats82 import PRIMARY,SECONDARY
    report=result["eco"]
    robust=lambda a,b:np.testing.assert_allclose(a,b,rtol=0,atol=1e-10)
    assert report["methods"]==list(METHODS) and report["fields"]==list(FIELDS)
    obs=np.array(report["units"])
    gaps=np.array(report["gap_scores"])
    assert obs.shape==(N,len(METHODS),2,len(FIELDS)) and gaps.shape==(N,len(METHODS),9)
    for pod in range(N):
        for j,method in enumerate(METHODS):
            for gi,g in enumerate((0,ROUNDS)):
                target=outside_home(pod,method if g else baseline(method),g)
                rows=load_json(target/"resumen.json")["rows"]
                comp=np.array([v["metrics"] for v in rows]).mean(0)
                rivals=np.array([np.mean([r["by_rival"] for k,r in enumerate(rows) if (k//SIZE)%2==rep],axis=0)
                                 for rep in range(2)]).reshape(-1)
                robust(comp[0],rivals.mean())
                comp[-1]=rivals.min()
                robust(comp,obs[pod,j,gi])
                robust(rivals,report["rivals"][pod][j][gi])
            raw=load_json(target/"juicio.json")["gap"]
            for k,v in enumerate(raw):
                marks=np.array([r["margins"] for r in v["records"]])
                robust(100*(marks>0).mean()+50*(marks==0).mean(),gaps[pod,j,k])
        anchors=load_json(outside_home(pod,"anclas",0)/"resumen.json")["rows"]
        robust(np.mean(np.reshape([a["metrics"] for a in anchors],(4,4,-1)),axis=0),report["anchors"][pod])
    def estimate(x, alpha):
        uncertainty=t.isf(alpha/2,len(x)-1)*np.std(x,ddof=1)/np.sqrt(len(x))
        return np.array([x.mean()-uncertainty,x.mean()+uncertainty])
    changes=obs[:,:,1,0]-obs[:,:,0,0]
    controls=np.array(report["anchors"])[:,0,0]-np.array(report["anchors"])[:,2,0]
    robust([np.mean(k) for k in np.array_split(controls,2)],report["controls"])
    errors=np.asarray(report["calibration"]["strength"])
    assert errors.shape==(N,8)
    robust(errors.mean(),report["calibration"]["mean"])
    robust((errors<=10).mean(),report["calibration"]["coverage"])
    calibrated=(errors.mean()<=5 and (errors<=10).mean()>=.75)
    assert calibrated==report["calibration"]["passed"]
    for a,b in (*PRIMARY,*SECONDARY):
        z=changes[:,METHODS.index(a)]-changes[:,METHODS.index(b)]
        core=report["effects"][a+"-"+b]
        lohi=estimate(z,.05/3 if (a,b) in PRIMARY else .05)
        robust(z,core["values"])
        robust(lohi,core["area"]["ci"])
        robust(z.mean(),core["area"]["mean"])
        halves=[v.mean() for v in np.array_split(z,2)]
        robust(halves,[p["mean"] for p in core["panels"]])
        assert (core["area"]["n"],core["positive"])==(N,int((z>0).sum()))
        if (a,b) in PRIMARY:
            assert core["passed"]==bool(z.mean()>=2 and lohi[0]>0 and min(halves)>0 and min(report["controls"])>=15 and (b!="donante" or calibrated))
    gap=gaps[:,:,:3].mean(2)-gaps[:,:,3:].mean(2)
    recent,league=map(METHODS.index,("reciente","liga"))
    contrast=gap[:,recent]-gap[:,league]
    specialization=report["specialization"]
    ni_area=estimate(obs[:,league,1,0]-obs[:,recent,1,0],.1)
    ni_worst=estimate(gaps[:,league,3:].min(1)-gaps[:,recent,3:].min(1),.1)
    robust(estimate(contrast,.05),specialization["reduction"]["ci"])
    robust(ni_area,specialization["ni_area"]["ci"])
    robust(ni_worst,specialization["ni_worst"]["ci"])
    assert specialization["passed"]==bool(contrast.mean()>=2 and estimate(contrast,.05)[0]>0 and all(x.mean()>0 for x in np.array_split(contrast,2)) and min(ni_area[0],ni_worst[0])>-2)
    for i,phase in enumerate(("before","after")):
        observed=np.array(matrices)[:,i]
        rr=result["cross"]["phases"][phase]
        robust(observed,rr["pairs"])
        means=observed.mean(0)
        robust(means,rr["mean"])
        edges=(means>55)&((observed>50).sum(0)>=6)
        np.testing.assert_array_equal(edges,rr["edges"])
        cycles={(a,b,c) for a,b,c in permutations(range(len(NODES)),3)
                if a==min(a,b,c) and edges[a,b] and edges[b,c] and edges[c,a]}
        assert cycles=={tuple(v) for v in rr["cycles"]}
    return True


def audit(stamp,workers):
    cohort=frozen(stamp)
    results=OUT/"resultados.json"
    data=load_json(results)
    sealed={tag:verify_seal(tag,cohort) for tag in ("juez","cruces")}
    assert data["source"]==cohort and data["judges"]==sealed
    jobs=[]
    for g in range(ROUNDS):
        prev=sha(OUT/("fundadores_sello.json" if g==0 else f"g{g-1}_sello.json"))
        jobs.extend((p,m,g,False,prev) for p,m in product(range(N),(*METHODS,DONOR)))
    jobs.extend((p,m,0,True,cohort) for p,m in product(range(N),(*BASES,"anclas")))
    jobs.extend((p,m,ROUNDS,True,cohort) for p,m in product(range(N),METHODS))
    sizes={tag:Counter() for tag in ("evolucion","fuente","juez","cruces")}
    methods={m:Counter() for m in (*METHODS,DONOR,"anclas")}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for label,method,count in pool.map(verify_life,jobs):
            sum_costs(sizes[label],count)
            sum_costs(methods[method],count)
        matrices=[]
        for counts,mat in pool.map(cross_audit,[(p,cohort) for p in range(N//2)]):
            sum_costs(sizes["cruces"],counts)
            matrices.append(mat)
    assert [sizes[tag]["lives"] for tag in ("evolucion","fuente","juez")]==[24576,3072,5888]
    gap_games=N*len(METHODS)*2*2*SIZE*9*16
    for tag in ("evolucion","fuente","juez"):
        v=sizes[tag]
        assert v["practice"]==480*v["lives"] and v["exam"]==432*v["lives"]+gap_games*(tag=="juez")
        assert v["arbitrated"]==5*v["lives"]
    assert sizes["cruces"]["arbitrated"]==2*32*(N//2)*2*len(NODES)**2
    timings={key:load_json(OUT/(key+"_tiempo.json"))["wall_s"] for key in ("fundadores","g0","g1","g2","juez","cruces")}
    assert verify_report_data(data,matrices)
    result=dict(verified=True,result=sha(results),cohort=cohort,judges=sealed,counts=sizes,
                per_method=methods,links=feedback(),partitions=numeric_seeds(),wall_seconds=timings,
                initial_probes=N*4*3*(32+64),gap_games=gap_games)
    commit(OUT/"auditoria.json",result)
    print("Auditoría 8.2 ·",sum(v["lives"] for v in sizes.values()),"vidas y",sizes["cruces"]["arbitrated"],"duelos cruzados verificados",flush=True)
