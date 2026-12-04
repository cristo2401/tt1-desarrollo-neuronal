"""Auditoría de estados, parentescos, comparaciones emparejadas y medidas públicas."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import numpy as np
from arena72 import referee
from base72 import digest,load_json,sha
from birth80 import Child,MARGIN,RATE
from canales83 import ArrowWorld,CHANNELS,TASKS,prepare,trial
from design82 import CUTS,SIZE,World
from design_r2 import read_group
from design83 import METHODS,MUTANTS,N,OUT,VERSION,history,roster
from diseno81 import commit
from genes83 import descriptor,distance,public_probes
from judge82 import public_set
from motor82 import Unit,births,deck,life_block
from vida81 import exams_inputs
from stats83 import PRIMARY

def check_close(x,y):
    np.testing.assert_allclose(x,y,rtol=0,atol=1e-9)


def mark(folder,tag,stamp,prev,cost):
    meta=load_json(folder/(tag+".recibo.json"))
    path=folder/(tag+".json.gz")
    assert (meta["contract"],meta["previous"],meta["sha"])==(stamp,prev,sha(path))
    cost["cpu_s"]+=meta["cpu"]
    cost["peak_mib"]=max(cost["peak_mib"],meta["peak_mib"])
    return read_group(path),meta["sha"]


def curves(summary, visits, exams):
    n=len(visits)
    visits=np.asarray(visits)
    y=np.empty((n,5,5))
    final=np.empty((n,3))
    for b,records in enumerate(exams):
        for cut,roles,score in records:
            mask=visits[:,b]==roles
            y[mask,b,CUTS.index(cut)]=score[mask]
            if (b,cut)==(4,96):
                final[np.arange(n),roles]=score
    areas=np.trapezoid(y,CUTS,axis=-1)/96
    by_op=np.stack([(areas*(visits==r)).sum(1)/(visits==r).sum(1) for r in range(3)],axis=1)
    hits=(y[:,:3,1:]>=60)&(y[:,:3,:-1]>=60)
    time=np.where(hits.any(2),np.array(CUTS)[1:][hits.argmax(2)],96)
    ret=(final.sum(1)-final[np.arange(n),visits[:,-1]])*.5
    data=np.column_stack((by_op.mean(1),areas.mean(1),y[:,0,0],np.trapezoid(y[:,:,:3],CUTS[:3],axis=2).mean(1)/24,
                          final.mean(1),ret,time.mean(1),100*hits.any(2).mean(1),by_op.min(1)))
    check_close(data,[r["metrics"] for r in summary["rows"]])
    check_close(by_op,[r["by_rival"] for r in summary["rows"]])


def verify_genes(p,m,stamp):
    folder=OUT/"vidas"/f"l{p:02d}"/m
    info=load_json(folder/"indices.json")
    summary=load_json(folder/"resumen.json")
    assert info["source"]==sha(folder/"resumen.json") and summary["source"]==stamp
    contract=digest([stamp,summary["units"]])
    assert contract==summary["contract"]
    counts=Counter()
    units=[]
    expected=[]
    families=[]
    for s in (0,1):
        genes,index,paths=roster(p,m,s)
        families.append((genes,index,paths))
        assert info["indices"][s]==index and info["ancestry"][s]==paths
        for j in range(SIZE):
            late=history(p,m,2)[s]["offspring"][j]
            for label in ("00","10","01","11"):
                idx=index[f"f/{j}/{label}"]
                actual=genes[idx]
                assert idx==index[f"i/{j}/{label}"]
                assert actual.values[RATE]==late["values"][RATE]*int(label[0])
                assert actual.values[MARGIN]==late["values"][MARGIN]*int(label[1])
            counts["G3"]+=1
        counts["paired_ancestors"]+=len(paths)
        counts["mutations"]+=len(paths)*2*MUTANTS
        for rep in range(4):
            w=World(VERSION+"/genes",p,0,s,rep)
            rivals=public_set(rep%2)
            units.append(Unit(w,genes,["plastico"]*len(genes),rivals))
            u=summary["units"][s*4+rep]
            assert u["world"]==w.__dict__ and u["modes"]==units[-1].modes
            assert u["opponents"]==[[r["id"],r["sha"]] for r in rivals]
            assert digest(u["genes"])==digest([g.to_dict() for g in genes])
            expected.extend(digest(Child(g,w.birth()).sealed()) for g in genes)
            counts["logical_lives"]+=len(index)
    starts=expected
    sizes=[len(u.genes) for u in units]
    worlds=[u.world for u in units for _ in u.genes]
    flat=[g for u in units for g in u.genes]
    visits=[w.visits() for w in worlds]
    exams=[]
    previous=None
    for b in range(5):
        raw,previous=mark(folder,f"b{b}",contract,previous,counts)
        assert raw["pos"]==b and starts==[row["start"] for row in raw["rows"]]
        starts=[]
        for j,r in enumerate(raw["rows"]):
            cp=r["checkpoint"]
            assert cp["phenotype"]["member"]["age"]==(b+1)*96 and cp["phenotype"]["pending"] is None
            assert cp["birth_seed"]==worlds[j].birth() and digest(cp["genome"])==digest(flat[j].to_dict())
            assert digest(cp)==r["end"] and len(r["tape"])==64
            starts.append(r["end"])
            counts["legal"]+=r["events"].get("legal",0)
            counts["wakes"]+=r["events"].get("reactivar",0)
            counts["states"]+=1
        batch=[deck(w.address(),"practica/juego",b,-1,w.visits()[b],48)[0] for w in worlds]
        tapes=np.stack([np.frombuffer(bytes.fromhex(a),np.uint8) for a in raw["witness"]["tapes"]])
        np.testing.assert_array_equal(referee(tapes,batch),raw["witness"]["margins"])
        ex=[]
        for test in raw["exams"]:
            marg=np.array([r["margins"] for r in test["records"]])
            assert marg.shape==(len(flat),16)
            score=100*((marg>0)+.5*(marg==0)).mean(1)
            ex.append((test["cut"],np.repeat(test["roles"],sizes),score))
            counts["exam_games"]+=marg.size
        exams.append(ex)
        if p==0 and m=="reciente" and b==0:
            assert digest(life_block(units,births(units),0))==digest(raw)
    curves(summary,visits,exams)
    assert previous==summary["chain"]
    counts["lives"]=len(flat)
    counts["practice_games"]=len(flat)*480
    counts["scouts"]=8*(480+432)
    counts["probe_games"]=8*16
    counts["probe_scouts"]=8*16
    off=0
    six=np.zeros((4,6))
    for i,u in enumerate(units):
        cues,x=public_probes(u.world)
        observed=info["probes"][i]
        assert observed["public_sha"]==digest([cues.tolist(),x.tolist()])
        _,ix,paths=families[u.world.side]
        start=3*(u.world.rep%2)
        for f,pair in enumerate(("00","10","01","11")):
            local=[summary["rows"][off+ix[f"f/{slot}/{pair}"]]["by_rival"] for slot in range(SIZE)]
            six[f,start:start+3]+=np.mean(local,axis=0)/4
        for j,epoch in product(paths,("G0","G3")):
            items=[]
            for k in range(MUTANTS):
                cp=raw["rows"][off+ix[f"v/{j}/{epoch}/{k}"]]["checkpoint"]
                items.append(descriptor(Child.rehydrate(cp),cues,x))
            check_close(distance(items),observed["values"][f"{j}/{epoch}"])
        off+=len(u.genes)
    return dict(counts),six.tolist()


def verify_channels(p,m,stamp):
    folder=OUT/"canales"/f"l{p:02d}"/m
    info=load_json(folder/"canales.json")
    assert info["registry"]==stamp
    previous=None
    counts=Counter()
    for s,log in enumerate(info["parents"]):
        group,expected=prepare(p,m,s)
        assert digest(expected)==digest(log) and log["bytes"][2:]==[128,128]
        counts["donors"]+=1
        counts["same_choice"]+=int(log["selected"]==log["random"])
        counts["only_one"]+=int(len(log["ids"])==1)
        counts["different_payloads"]+=int(len(set(log["packet_sha"]))>1)
        counts["calibration_games"]+=len(log["ids"])*32
        counts["full_bytes"]+=log["bytes"][1]
        assert log["active"]==[32]*4
        for task in TASKS:
            raw,previous=mark(folder,f"s{s}_{task}",digest([stamp,log]),previous,counts)
            age=[cp["phenotype"]["member"]["age"] for cp in raw["end"]]
            assert age==[96,576,96,96] and all(cp["birth_seed"]==group[0].birth_seed for cp in raw["end"])
            if log["selected"]==log["random"]:
                assert raw["end"][2]==raw["end"][3]
            addr=f"{VERSION}/transmision/{p}/{s}/{task}"
            aw=ArrowWorld(addr,p,"flechas",(2,),group[0].birth_seed)
            for cut,records in zip(CUTS,raw["records"],strict=True):
                for j,r in enumerate(records):
                    if task=="familiar":
                        margin=np.array(r["margins"])
                        expected_score=(100*(margin>0)+50*(margin==0)).mean()
                    else:
                        levels=exams_inputs(aw,0,cut,2,"clara")[3]
                        d=np.array(r["hits"])[None,:]-levels
                        expected_score=(100*(d>0)+50*(d==0)).mean()
                    check_close(expected_score,r["score"])
                    if log["selected"]==log["random"] and j==3:
                        assert r==records[2]
            if p==s==0 and m=="reciente":
                assert digest(trial(p,s,task,[Child.rehydrate(ch.sealed()) for ch in group]))==digest(raw)
            counts["lives"]+=4
            counts["practice_games"]+=4*96
            counts["exam_episodes"]+=4*len(CUTS)*16
    assert info["last"]==previous
    return dict(counts)


def job(args):
    p,m,stamp=args
    return verify_genes(p,m,stamp),verify_channels(p,m,stamp)


def audit(stamp,workers):
    out=[Counter(),Counter()]
    rivals=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for (gen,by_six),channels in pool.map(job,[(p,m,stamp) for p,m in product(range(N),METHODS)]):
            rivals.append(by_six)
            for total,section in zip(out,(gen,channels),strict=True):
                for k,v in section.items():
                    if k=="peak_mib":
                        total[k]=max(total[k],v)
                    else:
                        total[k]+=v
    g,c=out
    assert (g["G3"],g["paired_ancestors"],g["mutations"],c["lives"])==(768,192,2304,768)
    data=load_json(OUT/"resultados.json")
    assert data["registry"]==stamp
    fs,ev,ca=map(np.array,(data["genetic"],data["evolvability"],data["channels"]))
    assert fs.shape==(16,3,4,9) and ca.shape==(16,3,2,4,3) and ev.shape==(16,3,2,7)
    rival_areas=np.array(rivals).reshape(N,len(METHODS),4,6)
    check_close(rival_areas.mean(-1),fs[:,:,:,0])
    r=fs[:,1,: ,0]-fs[:,0,:,0]
    a=(r[:,1]+r[:,3]-r[:,0]-r[:,2])/2
    b=(r[:,2]+r[:,3]-r[:,0]-r[:,1])/2
    d=(ev[:,0,1]-ev[:,0,0]).T
    cm=ca.mean(1)[:,:,:,1]
    observed=[r[:,3],a,b,*d[:3],cm[:,0,2]-cm[:,0,3],cm[:,1,2]-cm[:,1,3],cm[:,1,1]-cm[:,1,0]]
    from scipy.stats import t
    for name,z in zip(PRIMARY,observed,strict=True):
        estimate=data["primary"][name]
        check_close(z,estimate["values"])
        half=t.isf(.05/6,15)*z.std(ddof=1)/4
        check_close([z.mean()-half,z.mean()+half],estimate["ci"])
        assert estimate["passed"]==bool(z.mean()>=estimate["threshold"] and z.mean()-half>0 and min(z[:8].mean(),z[8:].mean())>0)
    commit(OUT/"auditoria.json",dict(source=sha(OUT/"resultados.json"),registry=stamp,genes=g,canales=c,
                                    area_by_opponent=rival_areas.tolist(),verified=True))
    print("Auditoría ·",g["lives"],"vidas largas y",c["lives"],"vidas de transmisión",flush=True)
