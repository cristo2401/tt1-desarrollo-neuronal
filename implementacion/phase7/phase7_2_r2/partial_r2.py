"""New payoff twins with half of the old mapping intact. Separate protocol, fit and confirmation."""
from functools import lru_cache
import joblib
import numpy as np
from arena72 import freeze
from games_r1 import cue_actor,cue_board,randoms,EYE,points
from trials_r2 import views_of_peers
from worlds_r2 import practice
from design_r2 import (ROOT,OUT,ACTIONS,CUTS,GROUP,PAIRS,KNOWN,SIZES,SETUPS,seed,ticket,digest,load_json,save_json,
                       sha,seal,verify,parallel,worker_lock,group_file,write_group,read_group)
from player_r2 import Member,observe,execute
from development_r1 import proposal,commit
from selector_r2 import fit_estimator,predict,decisions,merit,read_policies

SPLITS={"parcial_ajuste":96,"parcial_seleccion":32,"parcial_principal":64,"parcial_replica":64}
HELD=("parcial_principal","parcial_replica")
ARMS=(*ACTIONS,"original_r2","reajustado","sin_copia")

def payoff(arrow,cue,league_ids):
    ids=np.asarray(league_ids)[:,None]
    use_new=(cue==1)&((arrow%2)==(ids%2))
    turn=np.where((ids//2)%2,3,1)
    return (arrow+use_new*turn)%4

def play(panel,keys,players,rivals,stream,e=None):
    exam=e is None
    reps=2*PAIRS if exam else 1
    many=[k for k in keys for _ in range(reps)]
    batch=[ticket("parcial",panel,i,j,stream,z//2,z%2) for i,j in keys for z in (range(reps) if exam else [e])]
    arrows,cues=cue_board(batch,"mixta" if exam else "B")
    akeys=np.array([v.actor for v in batch],dtype=np.uint64)
    rkeys=np.array([v.rival for v in batch],dtype=np.uint64)
    left=[v for m in players for v in [freeze(m)]*reps]
    a,data=cue_actor(left,arrows,cues,akeys,not exam)
    target=payoff(arrows,cues,[i for i,j in many])
    correct=a==target
    if exam:
        successful_rival=randoms(rkeys)<.55
    else:
        b,_=cue_actor(rivals,(arrows+2)%4,cues,rkeys)
        successful_rival=b==(target+2)%4
    delta=correct.astype(np.int8)-successful_rival.astype(np.int8)
    if exam:
        totals=np.stack([(correct&(cues==c)).sum(1) for c in (0,1)],axis=1).reshape(len(keys),reps,2).sum(1)
        return np.column_stack((100*totals/(20*reps),points(delta.sum(1)).reshape(-1,reps).mean(1)))
    x,z,p,tags=data
    return [dict(x=x[i],z=z[i],p=p[i],tag=tags[i],action=a[i],reward=delta[i],signature=EYE[cues[i]].mean(0))
            for i in range(len(players))]

def filepath(panel,first):
    return OUT/"parcial"/panel/f"{first:03d}.json.gz"

@lru_cache(maxsize=1)
def tuned():
    spec=load_json(OUT/"parcial_controlador.json")
    path=OUT/"parcial_bosque.joblib"
    if sha(path)!=spec["weights_sha"]:
        raise ValueError("reajuste ajeno al diagnóstico")
    return joblib.load(path),spec["threshold"]

def simulate(panel,first):
    is_held=panel in HELD
    arms=ARMS if is_held else ACTIONS
    keys=[(i,j) for i in range(first,first+GROUP) for j in (0,1)]
    parents=[Member(2,seed(panel,i,j,"nacer")) for i,j in keys]
    for e in range(48):
        tr=practice("opuesta",panel,keys,parents,["azar"]*len(keys),"educar",e,"A")
        for m,t in zip(parents,tr,strict=True):
            if e==3:
                rev=proposal(m,t)
                commit(m,t,rev,"solo_ruta")
            else:
                m.practice(t)
    for m in parents:
        m.fix_reference()
    anchor=play(panel,keys,parents,None,"juez")
    rivals=views_of_peers(parents)
    for e in range(4):
        traces=play(panel,keys,parents,rivals,"exponer",e)
        if e<3:
            for m,t in zip(parents,traces,strict=True):
                m.practice(t)
    players,rows=[],[]
    for k,(m,t) in enumerate(zip(parents,traces,strict=True)):
        before=digest(m.snapshot())
        rev=proposal(m,t)
        x,info=observe(m,t,rev)
        choices={a:a for a in ACTIONS}
        if is_held:
            model,th=tuned()
            pred=predict(model,x).reshape(1,2,2)
            choices["original_r2"]=read_policies("congelado")["aprendido"].choose(x)
            choices["reajustado"]=ACTIONS[decisions(pred,1.5,th)[0]]
            choices["sin_copia"]=("reusar","explorar")[decisions(pred[:,1:],1.5,th)[0]]
        row=dict(league=keys[k][0],member=keys[k][1],features=x.tolist(),before=before,anchor=anchor[k].tolist(),arms={})
        for arm in arms:
            child=m.clone()
            event=execute(child,t,rev,choices[arm])
            row["arms"][arm]=dict(choice=choices[arm],body=event["after"]["total"],scores=[])
            players.append(child)
        rows.append(row)
    width=len(arms); many=[k for k in keys for _ in arms]
    spar=[m.clone() for m in parents] if not is_held else []
    for e in range(65):
        if e in CUTS:
            score=play(panel,many,players,None,"juez")
            for k,s in enumerate(score):
                rows[k//width]["arms"][arms[k%width]]["scores"].append(s.tolist())
        if e==64:
            break
        if e%8==0:
            if is_held:
                opp=views_of_peers(players,width)
            else:
                spar_rivals=views_of_peers(spar)
                opp=[v for v in spar_rivals for _ in arms]
        if not is_held and e<56:
            st=play(panel,keys,spar,spar_rivals,"sparring",e)
            for m,t in zip(spar,st,strict=True):
                m.practice(t)
        tr=play(panel,many,players,opp,"practicar",e)
        for m,t in zip(players,tr,strict=True):
            m.practice(t)
    for k,m in enumerate(players):
        row=rows[k//width]["arms"][arms[k%width]]
        row["final_sha"]=digest(m.snapshot())
        if is_held:
            row["terminal"]=m.snapshot()
    return dict(panel=panel,first=first,rows=rows)

def run_group(job):
    panel,first=job
    f=filepath(panel,first)
    with worker_lock(f.with_suffix(".lock")):
        if f.exists():
            read_group(f)
        else:
            write_group(f,simulate(panel,first))

def load_partial(panel):
    return [row for i in range(0,SPLITS[panel],GROUP) for row in read_group(filepath(panel,i))["rows"]]

def fit_partial():
    weights=OUT/"parcial_bosque.joblib"
    def assemble(panel):
        xx,yy,group=[],[],[]
        def append(row,x,w):
            values=np.array([np.asarray(row["arms"][a]["scores"])[2:,:2].mean(0) for a in ACTIONS])
            xx.append(x);yy.append(values[1:]-values[0]);group.append(w)
        for idx,world in enumerate(KNOWN):
            for i in range(0,SIZES[panel],GROUP):
                records=read_group(group_file("gemelos",world,panel,i))["rows"]
                for r in records:
                    if r["setup"]=="libre" and r["offset"]==0:
                        append(r,r["arms"]["reusar"]["events"][0]["features"],idx)
        for r in load_partial("parcial_"+panel):
            append(r,r["features"],3)
        return np.array(xx),np.array(yy),np.array(group)
    x,y,_=assemble("ajuste")
    est=fit_estimator("bosque7",x,y.reshape(len(x),4))
    xv,yv,groups=assemble("seleccion")
    p=predict(est,xv).reshape(-1,2,2)
    actual=np.concatenate((np.zeros((len(xv),1,2)),yv),axis=1)
    options=[]
    for th in (0.,1.5,3.):
        idx=decisions(p,1.5,th)
        # Equalize the frequency penalty across worlds along with the outcomes.
        change=np.mean([np.mean(idx[groups==w]!=0) for w in range(4)])
        score=merit(actual[np.arange(len(idx)),idx],groups,[change])
        options.append(dict(threshold=th,score=score))
    winner=max(options,key=lambda d:(d["score"],d["threshold"]))
    tmp=weights.with_suffix(".pending")
    joblib.dump(est,tmp,compress=3)
    tmp.replace(weights)
    save_json(OUT/"parcial_controlador.json",dict(threshold=winner["threshold"],weights_sha=sha(weights),grid=options,
              training=len(x),validation=len(xv)))

def results():
    from results_r2 import intervals
    result={}
    for panel in HELD:
        rows=load_partial(panel);n=SPLITS[panel]
        scores={a:np.asarray([r["arms"][a]["scores"] for r in rows]).reshape(n,2,5,3).mean(1) for a in ARMS}
        scores={a:np.concatenate((s,s[:,:,:2].mean(2,keepdims=True)),2) for a,s in scores.items()}
        arms={}
        for a in ARMS:
            choices=[r["arms"][a]["choice"] for r in rows]
            arms[a]=dict(curve=intervals(scores[a],panel),choices={k:choices.count(k) for k in ACTIONS})
        dif={a+"-"+b:intervals(scores[a]-scores[b],panel)
             for a,b in (("copia","reusar"),("copia","explorar"),("reajustado","sin_copia"),("reajustado","original_r2"))}
        result[panel]=dict(arms=arms,contrasts=dif,
              copy_wins=all(dif["copia-"+b][-1][3][1]>0 for b in ("reusar","explorar")),
              learned_copy=arms["reajustado"]["choices"]["copia"]>0 and dif["reajustado-sin_copia"][-1][3][1]>0)
    count=0
    for panel,n in SPLITS.items():
        held=panel in HELD
        arms=len(ARMS) if held else len(ACTIONS)
        count+=2*n*(48+16+4+64*arms+16*5*arms+(0 if held else 56))
    out=dict(panels=result,total_games=count)
    save_json(OUT/"parcial_resultado.json",out)
    return out

def run(workers=16):
    registration=OUT/"parcial_registro.json"
    seal(registration,[ROOT/"TRANSFERENCIA_PARCIAL.md",ROOT/"partial_r2.py",OUT/"confirmacion_sello.json"])
    end=OUT/"parcial_sello.json"
    if end.exists():
        verify(end)
        return load_json(OUT/"parcial_resultado.json")
    def tasks(panels):
        return [(p,i) for p in panels for i in range(0,SPLITS[p],GROUP)]
    development=tasks(("parcial_ajuste","parcial_seleccion"))
    frozen=OUT/"parcial_congelado_sello.json"
    if frozen.exists():
        verify(frozen)
    else:
        parallel(run_group,development,workers)
        fit_partial()
        seal(frozen,[registration,OUT/"parcial_controlador.json",OUT/"parcial_bosque.joblib",
                     *[filepath(*j) for j in development]])
    confirmation=tasks(HELD)
    parallel(run_group,confirmation,workers)
    out=results()
    seal(end,[frozen,OUT/"parcial_resultado.json",*[filepath(*j) for j in confirmation]])
    return out
