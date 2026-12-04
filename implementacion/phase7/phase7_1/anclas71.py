"""Independent follow-up to the low A acquisition in the main experiment."""
from collections import Counter, defaultdict
from math import ceil
from time import perf_counter
import argparse
import numpy as np
from base71 import ROOT, OUT, PANELS, bootstrap, ci, digest, parallel, seal, verify, save_json, load_json, worker_lock
from learner71 import Life
from lives71 import practice
from game71 import play, points
from world71 import seed, roster, RETURN
from review71 import rejudge_training

EXTRA = OUT/"anclas"
DURATIONS = (32,64,96,128)
BRANCHES = ("dinamico","anatomia","congelado","sigue_A")
PAIRS = 32


def exam(m,op,panel,i,stream):
    initial = digest(m.snapshot())
    out = play(m,op,panel,i,stream,PAIRS)
    assert initial==digest(m.snapshot())
    return out.astype(int).tolist()


def score(raw):
    return float(points(np.array(raw)).mean())


def screened(a,b):
    return score(b)>=50 and score(b)-score(a)>=15


def one(job):
    panel,i,length=job
    public=panel=="ancla_piloto"
    home=EXTRA/panel/f"{i:03d}"
    end=home/"sello.json"
    with worker_lock(home/".lock"):
        if end.exists():
            verify(end)
            return
        clock=perf_counter()
        rivals=roster(panel,i)
        a,b=rivals["A"],rivals["B"]
        cap=1+(i//8+i%2)%2
        opt=load_json(OUT/"registro.json")["calibration"]
        m=Life("dinamico",cap,str(seed(panel,i,"birth")),opt)
        m=practice(home,"educacion",m,"azar",panel,i,"educacion",0,4,"full")
        screen0=exam(m,a,panel,i,"clasificacion")
        screens={}
        start=0
        for t in (DURATIONS if public else (length,)):
            m=practice(home,"base",m,a,panel,i,"adquisicion",start,t,"full")
            screens[str(t)]=exam(m,a,panel,i,"clasificacion")
            start=t
        record=dict(scores=screens,screen0=screen0,cap=cap,roster=rivals,life=i,area=panel)
        if not public:
            screen=screens[str(length)]
            eligible=screened(screen0,screen)
            state=m.snapshot()
            before={k:exam(m,rivals[k],panel,i,"juez") for k in ("A","B")}
            branches={}
            for name in BRANCHES:
                twin=Life.restore(state)
                mode={"anatomia":"weights","congelado":"frozen"}.get(name,"full")
                twin=practice(home,name+"_inter",twin,a if name=="sigue_A" else b,panel,i,
                              "intercambio",0,32,mode)
                after={k:exam(twin,rivals[k],panel,i,"juez") for k in ("A","B")}
                if name=="congelado":
                    assert digest(twin.snapshot())==digest(state) and before==after
                recovery={"0":after["A"]}
                for low,high in zip(RETURN[:-1],RETURN[1:],strict=True):
                    twin=practice(home,name+"_re",twin,a,panel,i,"recuperacion",low,high,
                                  "weights" if name=="anatomia" else "full")
                    recovery[str(high)]=exam(twin,a,panel,i,"juez")
                branches[name]=dict(after=after,recovery=recovery)
            record.update(eligible=eligible,before=before,branches=branches)
        record["seconds"]=perf_counter()-clock
        save_json(home/"juicio.json",record)
        seal(end,[home/"juicio.json",*(home/"bloques").glob("*.json")])


def lock_design(workers):
    reg=EXTRA/"registro_sello.json"
    if reg.exists():
        verify(reg)
        return load_json(EXTRA/"registro.json")
    for p in PANELS:
        verify(OUT/(p+"_sello.json"))
    from risk53 import policy
    policy()
    pub=EXTRA/"diseno_piloto.json"
    seal(pub,[ROOT/"ANCLA.md",ROOT/"anclas71.py",OUT/"registro_sello.json",*(OUT/(p+"_sello.json") for p in PANELS)])
    parallel(one,[("ancla_piloto",i,0) for i in range(16)],workers)
    records=[load_json(EXTRA/"ancla_piloto"/f"{i:03d}"/"juicio.json") for i in range(16)]
    rates={t:sum(screened(r["screen0"],r["scores"][str(t)]) for r in records) for t in DURATIONS}
    best=next((t for t in DURATIONS if rates[t]>=8),max(DURATIONS,key=lambda t:rates[t]))
    if rates[best]<4:
        raise RuntimeError(f"currículo insuficiente en el piloto público: {rates}")
    n=min(256,max(96,8*ceil((80/(rates[best]/16))/8)))
    assert not any((EXTRA/("ancla_"+p)).exists() for p in PANELS)
    manifest={}
    for p in PANELS:
        panel="ancla_"+p
        manifest[p]=[dict(i=i,birth=str(seed(panel,i,"birth")),rivals=roster(panel,i),
                          seeds={k:[str(seed(panel,i,"map",k,j)) for j in range(v)]
                                 for k,v in (("clasificacion",PAIRS),("juez",PAIRS),("educacion",2),
                                             ("adquisicion",best//2),("intercambio",16),("recuperacion",8))}) for i in range(n)]
    known={s for group in load_json(OUT/"particiones.json")["lives"].values() for row in group for seeds in row["worlds"].values() for s in seeds}
    keys=[key for group in manifest.values() for r in group for v in r["seeds"].values() for key in v]
    assert len(keys)==len(set(keys)) and not known.intersection(keys)
    save_json(EXTRA/"particiones.json",dict(lives=manifest))
    save_json(EXTRA/"registro.json",dict(n=n,length=best,n_public=16,public_counts={str(k):v for k,v in rates.items()},
                                        maps_per_seat=PAIRS,heldout_at_registration=0))
    seal(reg,[pub,EXTRA/"registro.json",EXTRA/"particiones.json",*(EXTRA/"ancla_piloto"/f"{i:03d}"/"sello.json" for i in range(16))])
    return load_json(EXTRA/"registro.json")


def values(row):
    pre={k:score(v) for k,v in row["before"].items()}
    ret={}
    for arm,v in row["branches"].items():
        after={k:score(scores) for k,scores in v["after"].items()}
        when=[t for t in RETURN if score(v["recovery"][str(t)])>=pre["A"]-3]
        ret[arm]=dict(A0=pre["A"],A32=after["A"],B0=pre["B"],B32=after["B"],
                      retention=after["A"]-pre["A"],**{"gain_B":after["B"]-pre["B"]},
                      recovered=100.*bool(when),restricted=min(when,default=16))
    ret["diferencias"]=dict(oportunidad=ret["dinamico"]["A32"]-ret["sigue_A"]["A32"],
                            estructura_A=ret["dinamico"]["A32"]-ret["anatomia"]["A32"],
                            estructura_B=ret["dinamico"]["B32"]-ret["anatomia"]["B32"])
    return ret


def replay(job):
    panel,i,length=job
    home=EXTRA/panel/f"{i:03d}"
    verify(home/"sello.json")
    row=load_json(home/"juicio.json")
    a,b=row["roster"]["A"],row["roster"]["B"]
    games=defaultdict(list)
    def check(cp,opp,stream,raw):
        state=Life.restore(load_json(home/"bloques"/(cp+".json"))["state"])
        assert exam(state,opp,panel,i,stream)==raw
        return len(raw)
    probes=check("educacion_00",a,"clasificacion",row["screen0"])
    for t,raw in row["scores"].items():
        probes+=check(f"base_{int(t)-4:02d}",a,"clasificacion",raw)
    if panel!="ancla_piloto":
        assert row["eligible"]==screened(row["screen0"],row["scores"][str(length)])
        for k in ("A","B"):
            probes+=check(f"base_{length-4:02d}",row["roster"][k],"juez",row["before"][k])
        for arm,v in row["branches"].items():
            for k in ("A","B"):
                probes+=check(arm+"_inter_28",row["roster"][k],"juez",v["after"][k])
            for t in RETURN[1:]:
                probes+=check(f"{arm}_re_{t-4:02d}",a,"juez",v["recovery"][str(t)])
    for path in (home/"bloques").glob("*.json"):
        block=load_json(path)
        name,stream,start,stop,mode=block["setup"]
        for ep,log in enumerate(block["episodes"],start):
            games[name].append((seed(panel,i,"map",stream,ep//2),ep%2,seed(panel,i,"opponent",stream,ep//2,ep%2),
                                log["actions"],log["public_return"]))
    for name,records in games.items():
        rejudge_training(name,records)
    return dict(practice=sum(map(len,games.values())),probes=probes)


def run(workers):
    with worker_lock(EXTRA/"campana.lock"):
        reg=lock_design(workers)
        print(f"Suplemento registrado: {reg['length']} episodios de A y {reg['n']} vidas por panel.",flush=True)
        end=EXTRA/"resultado_sello.json"
        if end.exists():
            verify(end)
            return load_json(EXTRA/"resultado.json")
        from risk53 import policy
        policy()
        result={}
        counts={}
        for name in ("piloto",*PANELS):
            panel="ancla_"+name
            n=16 if name=="piloto" else reg["n"]
            jobs=[(panel,i,reg["length"]) for i in range(n)]
            if name!="piloto":
                parallel(one,jobs,workers)
            checked=parallel(replay,jobs,workers)
            counts[name]={k:sum(c[k] for c in checked) for k in ("practice","probes")}
            if name=="piloto":
                continue
            raw=[load_json(EXTRA/panel/f"{i:03d}"/"juicio.json") for i in range(n)]
            summaries={}
            for group,rows in (("todas",raw),("anclas",[r for r in raw if r["eligible"]])):
                vals=[values(r) for r in rows]
                draws=bootstrap(panel+group,len(rows)) if rows else None
                table={arm:{k:ci([r[arm][k] for r in vals],draws) for k in item} for arm,item in vals[0].items()} if rows else {}
                summaries[group]=dict(n=len(rows), estimates=table)
            z=summaries["anclas"]
            d=z["estimates"].get("dinamico",{}).get("retention",{})
            result[name]=dict(groups=summaries,retains=z["n"]>=32 and d.get("lo",-100)>-3,
                              loses=z["n"]>=32 and d.get("hi",100)<-3)
            print(f"{panel}: {z['n']} anclas de {n} vidas.",flush=True)
        save_json(EXTRA/"resultado.json",dict(panels=result,verified=counts))
        seals=[s for s in EXTRA.glob("ancla_*/*/sello.json")]
        seal(end,[EXTRA/"resultado.json",EXTRA/"registro_sello.json",*seals])
        return load_json(EXTRA/"resultado.json")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=16)
    run(p.parse_args().workers)
