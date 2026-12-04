import numpy as np
from arena72 import freeze
from design_r1 import (ROOT,OUT,GROUP,CUTS,seed,ticket,digest,sha,save_json,load_json,worker_lock,
                       seal,verify,parallel,band)
from development_r1 import PlayerR1, proposal, commit, physical
from trials_r1 import practice,evaluate,serialize_trace
from games_r1 import cue_actor,OPPOSITE

ARMS=("reusar","copia","brusca","uniforme")
PANELS=("diagnostico_1","diagnostico_2")
N=64

def initial_probability(m):
    arr=np.tile(np.arange(4),10)[None,:]
    model=[freeze(m)]
    out=[]
    for cue in (0,1):
        _,data=cue_actor(model,arr,np.full_like(arr,cue),np.array([1],dtype=np.uint64),True)
        p=data[2][0]
        target=OPPOSITE[arr[0]] if cue else arr[0]
        out.append(float(p[np.arange(40),target].mean()))
    return out

def trial(job):
    panel,first=job
    dest=OUT/"diagnostico"/panel/f"{first:03d}.json"
    with worker_lock(dest.with_suffix(".lock")):
        if dest.exists():
            load_json(dest)
            return
        keys=[(i,j) for i in range(first,first+GROUP) for j in (0,1)]
        parents=[PlayerR1(1+(i+j)%2,seed(panel,i,j,"nacer")) for i,j in keys]
        for e in range(48):
            traces=practice("consigna",panel,keys,parents,["azar"]*len(keys),"educar",e,"A")
            for m,t in zip(parents,traces,strict=True):
                if e==3:
                    rev=proposal(m,t)
                    commit(m,t,rev,"solo_ruta")
                else:
                    m.practice(t)
        anchor=evaluate("consigna",panel,keys,parents,"juez")
        for e in range(4):
            traces=practice("consigna",panel,keys,parents,["referencia"]*len(keys),"cambiar",e,"B")
            if e<3:
                for m,t in zip(parents,traces,strict=True):
                    m.practice(t)
        players=[]
        rows=[]
        for k,(key,m,t) in enumerate(zip(keys,parents,traces,strict=True)):
            pre=m.snapshot()
            rev=proposal(m,t)
            row=dict(league=key[0],member=key[1],cap=m.body.heads[0].capacity,
                     before_sha=digest(pre),before=pre,trace=serialize_trace(t),anchor=anchor[k].tolist(),arms={})
            for a in ARMS:
                child=m.clone()
                ev=commit(child,t,rev,"brusca" if a=="uniforme" else a)
                if a=="uniforme":
                    for h in child.body.heads:
                        h.live[ev["source"]]=-h.common.copy()
                    ev["choice"]="uniforme"
                    # The new initialization supersedes the abrupt control's transient TV.
                    ev.pop("site_tv")
                prob=initial_probability(child)
                if a=="uniforme":
                    assert abs(prob[1]-.25)<1e-14
                    if row["cap"]==1:
                        assert abs(prob[0]-.25)<1e-14
                row["arms"][a]=dict(scores=[],prob=prob,event=ev)
                players.append(child)
            rows.append(row)
        many=[k for k in keys for _ in ARMS]
        for e in range(65):
            if e in CUTS:
                v=evaluate("consigna",panel,many,players,"juez")
                for k,s in enumerate(v):
                    rows[k//4]["arms"][ARMS[k%4]]["scores"].append(s.tolist())
            if e<64:
                tr=practice("consigna",panel,many,players,["referencia"]*len(many),"practica",e,"B")
                for m,t in zip(players,tr,strict=True):
                    m.practice(t)
        for k,m in enumerate(players):
            rows[k//4]["arms"][ARMS[k%4]]["end"]=m.snapshot()
        save_json(dest,dict(rows=rows,panel=panel,first=first))

def run():
    reg=OUT/"diagnostico_registro.json"
    files=[OUT/"evaluacion_sello.json",ROOT/"DIAGNOSTICO.md",ROOT/"diagnostic_r1.py"]
    seal(reg,files)
    all_jobs=[(p,i) for p in PANELS for i in range(0,N,GROUP)]
    raw=[OUT/"diagnostico"/p/f"{i:03d}.json" for p,i in all_jobs]
    locked=OUT/"diagnostico_sello.json"
    if locked.exists():
        verify(locked)
        return load_json(OUT/"diagnostico_resultado.json")
    from risk53 import policy
    policy()
    parallel(trial,all_jobs,16)
    result={}
    for panel in PANELS:
        result[panel]={}
        rows=[r for p in raw if p.parent.name==panel for r in load_json(p)["rows"]]
        for cap in (1,2):
            pool=[r for r in rows if r["cap"]==cap]
            assert [r["league"] for r in pool]==list(range(N))
            v={a:np.array([r["arms"][a]["scores"] for r in pool]) for a in ARMS}
            res={}
            def by_cut(w):
                return [[band(s,panel) for s in (w[:,i,0],w[:,i,1],w[:,i,:2].mean(1),w[:,i,2])]
                        for i in range(len(CUTS))]
            for a in ARMS:
                res[a]=dict(curve=by_cut(v[a]),vs_reuse=by_cut(v[a]-v["reusar"]),vs_copy=by_cut(v[a]-v["copia"]),
                            vs_zero=by_cut(v[a]-v["brusca"]),
                            initial_probability=np.mean([r["arms"][a]["prob"] for r in pool],0).tolist(),
                            retention=band(v[a][:,-1,0]-[r["anchor"][0] for r in pool],panel),
                            params=float(np.mean([r["arms"][a]["event"]["after"]["total"] for r in pool])))
            val=res["uniforme"]
            ba=val["vs_reuse"][-1]
            ok=val["vs_copy"][-1][1][1]>0 and ba[2][0]>=3 and ba[2][1]>0 and ba[0][1]>-3
            result[panel][str(cap)]=dict(arms=res,conditions=bool(ok),n_leagues=N)
    obj=dict(panels=result,total_games=2*N*2*(48+4+4*64+16*(1+4*5)),
             primary_passed=all(result[p]["2"]["conditions"] for p in PANELS))
    save_json(OUT/"diagnostico_resultado.json",obj)
    seal(locked,[reg,*raw,OUT/"diagnostico_resultado.json"])
    return obj
