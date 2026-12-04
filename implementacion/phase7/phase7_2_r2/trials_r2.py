"""Shared education, single-decision twins and leagues of two independently learning members."""
from time import process_time,perf_counter
import numpy as np
from arena72 import freeze
from design_r2 import (ACTIONS,ARMS,CUTS,GROUP,SETUPS,R1,OUT,seed,family,digest,worker_lock,load_json,
                       group_file,read_group,write_group)
from development_r1 import proposal,commit as legacy_commit,physical,FEATURES as LEGACY_FEATURES
from player_r2 import Member,configure_start,observe,rule,execute
from trigger_r1 import Frozen as Legacy
from trials_r1 import names
from worlds_r2 import practice,evaluate,crossplay

def views_of_peers(players,width=1):
    views=[freeze(m) for m in players]
    return [views[((k//width)^1)*width+k%width] for k in range(len(players))]

def rotate_rule(world,first):
    return "giro_izq" if world=="giro" and first//GROUP%2 else world

def bundle(kind,world,panel,first):
    keys=[(i,j) for i in range(first,first+GROUP) for j in (0,1)]
    players=[Member(2,seed(family(world),panel,kind,i,j,"nacer")) for i,j in keys]
    warm=[names(k,"A") if world=="morpho" else "azar" for k in keys]
    for e in range(48):
        traces=practice(world,panel,keys,players,warm,kind+"_educacion",e,"A")
        for m,t in zip(players,traces,strict=True):
            if e==3:
                review=proposal(m,t)
                legacy_commit(m,t,review,"solo_ruta")
            else:
                m.practice(t)
    for m in players:
        m.fix_reference()
    anchors=evaluate(world,panel,keys,players,kind+"_examen")
    new_keys,start,models,an=[],[],[],[]
    for i in range(GROUP):
        for setup in SETUPS:
            for j in (0,1):
                m=players[2*i+j].clone()
                configure_start(m,setup)
                assert freeze(m)==freeze(players[2*i+j])
                new_keys.append(keys[2*i+j])
                models.append(m)
                start.append(setup)
                an.append(anchors[2*i+j])
    # Half of the teacher's checkpoints are the initial opportunity. Others include decisions during adaptation.
    offset=(0,16,0,32,0,48,0,32)[(first//GROUP)%8] if kind=="gemelos" else 0
    for e in range(offset+4):
        if e%8==0:
            rivals=views_of_peers(models)
        traces=practice(world,panel,new_keys,models,rivals,kind+"_exposicion",e,"B")
        if e==offset+3:
            break
        for k,(m,t) in enumerate(zip(models,traces,strict=True)):
            if e%16==3:
                rev=proposal(m,t)
                i,j=new_keys[k]
                which=seed(panel,kind,i,j,e,"accion_de_cobertura")%len(ACTIONS)
                execute(m,t,rev,ACTIONS[which])
            else:
                m.practice(t)
    return new_keys,start,models,traces,an,offset

def rival_course(world,panel,keys,start,stream):
    """Common changing rivals for all teacher actions, trained only on the sparring league."""
    players=[m.clone() for m in start]
    course=[]
    for e in range(57):
        if e%8==0:
            rivals=views_of_peers(players)
            course.append(rivals)
        if e==56:
            break
        tr=practice(world,panel,keys,players,rivals,stream,e,"B")
        for k,(m,t) in enumerate(zip(players,tr,strict=True)):
            if (e+1)%16==0:
                rev=proposal(m,t)
                i,j=keys[k]
                choice=ACTIONS[seed(panel,i,j,"sparring",e)%len(ACTIONS)]
                execute(m,t,rev,choice)
            else:
                m.practice(t)
    return course

def controllers(panel):
    from selector_r2 import read_policies
    frozen=read_policies("aspirantes" if panel=="ensayo" else "congelado")
    if panel=="ensayo":
        return tuple(["reusar",*frozen]),frozen
    return ARMS,frozen

def decide(arm,x,model,legacy,shadow):
    if arm in ACTIONS:
        return arm
    if arm=="legado_r1":
        return legacy.choose(x[:len(LEGACY_FEATURES)])
    if arm=="regla":
        return rule(x)
    if arm=="copia_acoplada":
        return "reusar" if shadow=="reusar" else "copia"
    return model[arm].choose(x)

def common_event(m,trace,rev,x,info,choice):
    ev=execute(m,trace,rev,choice)
    return dict(features=x.tolist(),available=info,choice=choice,op=ev["op"],source=ev["source"],target=ev["target"],
                victim=ev["victim"],removal=ev["removal"],lost_routes=ev["lost_routes"],body=ev["after"]["total"],
                site_tv=ev["site_tv"],native=ev["native"])

def simulate(job):
    kind,requested,panel,first=job
    world=rotate_rule(requested,first)
    keys,setup,parents,traces,anchors,offset=bundle(kind,world,panel,first)
    teach=kind=="gemelos"
    arms,policies=(ACTIONS,{}) if teach else controllers(panel)
    legacy=Legacy(load_json(R1/"artifacts"/"controlador.json")) if "legado_r1" in arms else None
    rows=[]
    players=[]
    for k,(m,t) in enumerate(zip(parents,traces,strict=True)):
        state=m.snapshot()
        rev=proposal(m,t)
        x,info=observe(m,t,rev)
        i,j=keys[k]
        row=dict(league=i,member=j,setup=setup[k],offset=offset,anchor=anchors[k].tolist(),pre_sha=digest(state),
                 identity=m.identity,arms={})
        # Every group can be regenerated. Save full decision inputs for a balanced sample in each partition.
        if first==0:
            row.update(before=state,trace={n:v.tolist() for n,v in t.items()})
        shadow=None
        for a in arms:
            p=m.clone()
            chosen=decide(a,x,policies,legacy,shadow)
            if a=="aprendido":
                shadow=chosen
            ev=common_event(p,t,rev,x,info,chosen)
            row["arms"][a]=dict(events=[ev],scores=[],body_sum=0,peer=[],age0=p.age)
            players.append(p)
        rows.append(row)
    width=len(arms)
    many_keys=[key for key in keys for _ in arms]
    course=rival_course(world,panel,keys,parents,"profesor_rivales") if teach else None
    for e in range(65):
        if e in CUTS:
            scores=evaluate(world,panel,many_keys,players,kind+"_examen")
            for k,s in enumerate(scores):
                rows[k//width]["arms"][arms[k%width]]["scores"].append(s.tolist())
        if e==64:
            break
        if e%8==0:
            peers=([p for p in course[e//8] for _ in arms] if teach else views_of_peers(players,width))
            for k,v in enumerate(peers):
                rows[k//width]["arms"][arms[k%width]]["peer"].append(digest(v))
        tr=practice(world,panel,many_keys,players,peers,kind+"_practica",e,"B")
        shadow=None
        for k,(p,t) in enumerate(zip(players,tr,strict=True)):
            a=arms[k%width]
            val=rows[k//width]["arms"][a]
            val["body_sum"]+=physical(p)["total"]
            if not teach and e+1 in (16,32,48):
                rev=proposal(p,t)
                x,info=observe(p,t,rev)
                chosen=decide(a,x,policies,legacy,shadow)
                if a=="aprendido":
                    shadow=chosen
                val["events"].append(common_event(p,t,rev,x,info,chosen))
            else:
                p.practice(t)
    for k,p in enumerate(players):
        a=arms[k%width]
        val=rows[k//width]["arms"][a]
        val["terminal_sha"]=digest(p.snapshot())
        val["view_sha"]=digest(freeze(p))
        if not teach and panel!="ensayo" or first==0:
            val["terminal"]=p.snapshot()
    if not teach and panel!="ensayo":
        for rival in ("reusar","regla"):
            rival_index=arms.index(rival)
            other=[players[((k//width)^1)*width+rival_index] for k in range(len(players))]
            pts=crossplay(world,panel,many_keys,players,other)
            for k,s in enumerate(pts):
                rows[k//width]["arms"][arms[k%width]].setdefault("crossplay",{})[rival]=float(s)
    return dict(kind=kind,world=requested,rule=world,panel=panel,first=first,arms=arms,rows=rows)

def run_group(job):
    dest=group_file(*job)
    with worker_lock(dest.with_suffix(".lock")):
        if dest.exists():
            obj=read_group(dest)
            if (obj["kind"],obj["world"],obj["panel"],obj["first"])!=job:
                raise ValueError("procedencia incorrecta del grupo")
            return
        wall,cpu=perf_counter(),process_time()
        record=simulate(job)
        record.update(cpu_s=process_time()-cpu,wall_s=perf_counter()-wall)
        write_group(dest,record)
