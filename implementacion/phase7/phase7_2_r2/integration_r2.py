"""Autonomous three-action policy. Calibration and a fresh live league for all five scenarios."""
from collections import Counter
from functools import lru_cache
import numpy as np
from design_r2 import (ROOT,OUT,GROUP,SETUPS,CUTS,KNOWN,seed,family,read_group,write_group,load_json,save_json,
                       seal,verify,sha,digest,parallel,worker_lock)
from development_r1 import proposal,commit as legacy_commit,FEATURES as OLD
from player_r2 import Member,configure_start,observe,execute,FEATURES
from trials_r2 import views_of_peers,bundle,rotate_rule
from worlds_r2 import practice,evaluate
from selector_r2 import predict,read_policies,decisions
from partial_r2 import play as partial_play,tuned
from arena72 import freeze

SPLITS={"union_ensayo":32,"union_principal":64,"union_replica":64}
HELD=("union_principal","union_replica")
FAMILIES=(*KNOWN,"parcial","giro")
MARGINS={"m0":0.,"m1":1.5,"m2":3.}
ARMS=("reusar","r2","directo","integrado","gemelo_uniforme")

class IntegratedController:
    def __init__(self,margin):
        self.margin=margin
        self.base=read_policies("congelado")["aprendido"]
        self.partial,self.threshold=tuned()

    @classmethod
    @lru_cache(maxsize=1)
    def load(cls):
        config=load_json(OUT/"integrado.json")
        if config["feature_order"]!=list(FEATURES):
            raise ValueError("sensores incompatibles")
        for name,h in config["dependencies"].items():
            if sha(OUT/name)!=h:
                raise ValueError(f"pesos incompatibles en {name}")
        return cls(config["margin"])

    def signals(self,x):
        baseline=self.base.choose(x)
        values=predict(self.partial,x).reshape(2,2)
        utility=values.mean(1)-1.5*np.maximum(0.,-values[:,0]-2.)
        margin=float(utility[0]-max(0.,utility[1]))
        use_copy=bool(x[len(OLD)+2] and not x[len(OLD)+3])
        direct=("reusar","copia","explorar")[decisions(values[None],1.5,self.threshold)[0]]
        return baseline,margin,use_copy,direct

    def choose(self,x):
        baseline,adv,allowed,_=self.signals(x)
        return "copia" if allowed and adv>self.margin else baseline

    def choose_and_apply(self,member,trace):
        review=proposal(member,trace)
        x,_=observe(member,trace,review)
        return execute(member,trace,review,self.choose(x))

def partial_parents(panel,first):
    keys=[(i,j) for i in range(first,first+GROUP) for j in (0,1)]
    parents=[Member(2,seed("flechas",panel,"liga",i,j,"nacer")) for i,j in keys]
    for e in range(48):
        traces=practice("opuesta",panel,keys,parents,["azar"]*len(keys),"liga_educacion",e,"A")
        for m,t in zip(parents,traces,strict=True):
            if e==3:
                r=proposal(m,t)
                legacy_commit(m,t,r,"solo_ruta")
            else:
                m.practice(t)
    for m in parents:
        m.fix_reference()
    anchor=partial_play(panel,keys,parents,None,"liga_examen")
    many,sets,players,anchors=[],[],[],[]
    for i in range(GROUP):
        for s in SETUPS:
            for j in (0,1):
                k=2*i+j
                m=parents[k].clone()
                configure_start(m,s)
                players.append(m);many.append(keys[k]);sets.append(s);anchors.append(anchor[k])
    peers=views_of_peers(players)
    for e in range(4):
        tr=partial_play(panel,many,players,peers,"liga_exposicion",e)
        if e<3:
            for m,t in zip(players,tr,strict=True):
                m.practice(t)
    return many,sets,players,tr,anchors

def filepath(world,panel,first):
    return OUT/"integracion"/panel/world/f"{first:03d}.json.gz"

def run_choice(arm,sig,margin,shadow):
    baseline,adv,allowed,direct=sig
    if arm=="r2":
        return baseline
    if arm=="directo":
        return direct
    if arm=="reusar":
        return "reusar"
    if arm=="gemelo_uniforme":
        if shadow is None:
            raise ValueError("falta decisión emparejada")
        return "explorar" if shadow=="copia" else shadow
    threshold=MARGINS[arm] if arm in MARGINS else margin
    return "copia" if allowed and adv>threshold else baseline

def event(p,t,r,x,sig,choice):
    ev=execute(p,t,r,choice)
    return dict(choice=choice,target=ev["target"],victim=ev["victim"],op=ev["op"],cost=ev["after"]["total"],
                lost=ev["lost_routes"],signals=[sig[0],sig[1],sig[2],sig[3]],x=x.tolist())

def simulate(job):
    name,panel,first=job
    world=rotate_rule(name,first)
    held=panel in HELD
    ctl=IntegratedController.load() if held else IntegratedController(0.)
    arms=ARMS if held else ("r2",*MARGINS)
    if name=="parcial":
        keys,sets,parents,tr,anchor=partial_parents(panel,first)
    else:
        keys,sets,parents,tr,anchor,_=bundle("liga",world,panel,first)
    rows=[];players=[]
    for k,(m,t) in enumerate(zip(parents,tr,strict=True)):
        r=proposal(m,t)
        x,_=observe(m,t,r)
        sig=ctl.signals(x)
        row=dict(league=keys[k][0],member=keys[k][1],setup=sets[k],anchor=anchor[k].tolist(),arms={})
        shadow=None
        for a in arms:
            v=m.clone()
            choice=run_choice(a,sig,ctl.margin,shadow)
            if a=="integrado":
                shadow=choice
            row["arms"][a]=dict(events=[event(v,t,r,x,sig,choice)],scores=[],peers=[])
            players.append(v)
        rows.append(row)
    width=len(arms);many=[k for k in keys for _ in arms]
    for e in range(65):
        if e in CUTS:
            scores=(partial_play(panel,many,players,None,"liga_examen") if name=="parcial" else
                    evaluate(world,panel,many,players,"liga_examen"))
            for idx,s in enumerate(scores):
                rows[idx//width]["arms"][arms[idx%width]]["scores"].append(s.tolist())
        if e==64:
            break
        if e%8==0:
            peers=views_of_peers(players,width)
            for idx,v in enumerate(peers):
                rows[idx//width]["arms"][arms[idx%width]]["peers"].append(digest(v))
        traces=(partial_play(panel,many,players,peers,"liga_practica",e) if name=="parcial" else
                practice(world,panel,many,players,peers,"liga_practica",e,"B"))
        shadow=None
        for idx,(p,t) in enumerate(zip(players,traces,strict=True)):
            if e+1 not in (16,32,48):
                p.practice(t)
                continue
            a=arms[idx%width]
            rev=proposal(p,t)
            x,_=observe(p,t,rev)
            sig=ctl.signals(x)
            choice=run_choice(a,sig,ctl.margin,shadow)
            if a=="integrado":
                shadow=choice
            rows[idx//width]["arms"][a]["events"].append(event(p,t,rev,x,sig,choice))
    for k,p in enumerate(players):
        a=arms[k%width]
        item=rows[k//width]["arms"][a]
        state=p.snapshot()
        item["terminal_sha"]=digest(state)
        if held and (a=="integrado" or first==0):
            item["terminal"]=state
    return dict(world=world,panel=panel,first=first,rows=rows)

def group(job):
    file=filepath(*job)
    with worker_lock(file.with_suffix(".lock")):
        if file.exists():
            read_group(file)
        else:
            write_group(file,simulate(job))

def rows_for(w,p):
    return [r for i in range(0,SPLITS[p],GROUP) for r in read_group(filepath(w,p,i))["rows"]]

def score_arrays(rows,arms,n):
    return {a:np.asarray([r["arms"][a]["scores"] for r in rows]).reshape(n,3,2,5,3) for a in arms}

def select_margin():
    values={a:{} for a in MARGINS}
    panel="union_ensayo"
    for w in (*KNOWN,"parcial"):
        rows=rows_for(w,panel)
        scores=score_arrays(rows,("r2",*MARGINS),SPLITS[panel])
        for a in MARGINS:
            diff=(scores[a]-scores["r2"])[:,:,:,-1,:2]
            if w=="parcial":
                diff=diff[:,:2]
            values[a][w]=[float(diff[...,0].mean()),float(diff.mean())]
    worst={a:min(min(values[a][w]) for w in KNOWN) for a in MARGINS}
    pool=[a for a in MARGINS if worst[a]>=-2.]
    admissible=bool(pool)
    if not pool:
        pool=[a for a in MARGINS if worst[a]==max(worst.values())]
    best=max(values[a]["parcial"][1] for a in pool)
    chosen=max((a for a in pool if values[a]["parcial"][1]>=best-.25),key=MARGINS.get)
    deps=("congelado.json","estimadores.joblib","parcial_controlador.json","parcial_bosque.joblib")
    save_json(OUT/"integrado.json",dict(margin=MARGINS[chosen],validation=values,admissible=admissible,
              feature_order=FEATURES,dependencies={n:sha(OUT/n) for n in deps}))

def results():
    from results_r2 import intervals,scores4
    data={}
    for p in HELD:
        data[p]={}
        decision={}
        for w in FAMILIES:
            rows=rows_for(w,p)
            scores=score_arrays(rows,ARMS,SPLITS[p])
            world={}
            for g,indices in {"todas":[0,1,2],"preservable":[0,1],"unica":[2]}.items():
                selected=[r for r in rows if SETUPS.index(r["setup"]) in indices]
                panels={a:scores4(v[:,indices].mean((1,2))) for a,v in scores.items()}
                raw=panels["integrado"]
                c={a:intervals(raw-v,p) for a,v in panels.items() if a!="integrado"}
                policies={}
                for a,v in panels.items():
                    history=[r["arms"][a] for r in selected]
                    choices=[e["choice"] for t in history for e in t["events"]]
                    policies[a]=dict(curve=intervals(v,p),choices=dict(Counter(choices)),
                        initial=dict(Counter(t["events"][0]["choice"] for t in history)),
                        cuts_choices=[dict(Counter(t["events"][k]["choice"] for t in history)) for k in range(4)],
                        peers_mean=float(np.mean([len(set(t["peers"])) for t in history])))
                world[g]=dict(arms=policies,contrasts=c)
            data[p][w]=world
            c=world["todas"]["contrasts"]
            if w in KNOWN:
                decision[w+"_preserva_r2"]=all(c["r2"][-1][col][1]>-3 for col in (0,3))
            if w=="opuesta":
                v=c["reusar"][-1][3]
                decision["opuesta_mejora_reuso"]=v[0]>=3 and v[1]>0
            if w=="parcial":
                q=world["preservable"]["contrasts"]
                decision["parcial_mejora_r2"]=q["r2"][-1][3][1]>0
                decision["parcial_mejora_uniforme"]=q["gemelo_uniforme"][-1][3][1]>0
        count=Counter()
        for w in FAMILIES:
            count.update(data[p][w]["todas"]["arms"]["integrado"]["choices"])
        decision["tres_acciones"]=all(count[a]>0 for a in ("reusar","copia","explorar"))
        data[p]["decision"]=dict(conditions=decision,passed=all(decision.values()),counts=dict(count))
    matches=0
    for p,n in SPLITS.items():
        for w in (FAMILIES if p in HELD else (*KNOWN,"parcial")):
            exam=32 if w=="morpho" else 16
            arms=len(ARMS) if p in HELD else 1+len(MARGINS)
            matches+=2*n*(48+exam)+6*n*(4+arms*(64+5*exam))
    out=dict(panels=data,passed=all(data[p]["decision"]["passed"] for p in HELD),total_games=matches)
    save_json(OUT/"integrado_resultado.json",out)
    return out

def run(workers=16):
    reg=OUT/"integracion_registro.json"
    seal(reg,[OUT/"parcial_sello.json",OUT/"confirmacion_sello.json",ROOT/"INTEGRACION.md",ROOT/"integration_r2.py"])
    sealed=OUT/"integracion_sello.json"
    if sealed.exists():
        verify(sealed)
        return load_json(OUT/"integrado_resultado.json")
    stage=OUT/"integrado_congelado_sello.json"
    if stage.exists():
        verify(stage)
    else:
        tasks=[(w,"union_ensayo",i) for w in (*KNOWN,"parcial") for i in range(0,SPLITS["union_ensayo"],GROUP)]
        parallel(group,tasks,workers)
        select_margin()
        seal(stage,[reg,OUT/"integrado.json",*[filepath(*j) for j in tasks]])
    tasks=[(w,p,i) for p in HELD for w in FAMILIES for i in range(0,SPLITS[p],GROUP)]
    parallel(group,tasks,workers)
    out=results()
    seal(sealed,[stage,OUT/"integrado_resultado.json",*[filepath(*j) for j in tasks]])
    return out
