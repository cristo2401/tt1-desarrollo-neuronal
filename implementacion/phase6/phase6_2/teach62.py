"""Expose twins to matched lessons and resume disconnected native learners for interference."""
import json
from time import perf_counter, process_time
import numpy as np
from base62 import OUT, PILOT, npz, rng, unit
from ecology62 import World, assign, entropy, logits, mentors, probabilities
from anatomy53 import CODES, body_parameters
from experiment import sha
from life53 import Learner, Visit
from neurodev_galaxy2.durability import load_json, save_json
from risk53 import policy
from sensors53 import ARITY

ARMS=("uniforme","uniforme_prob","adaptativo","adaptativo_prob","vivo_prob","suavizado","permutado",
      "otro_alumno","hermano","externo")
TIMES=("inicio","inmediato","visita1","visita2","visita3","diferido")

def smooth_distribution(y,arity,goal):
    low,high=1/arity,1.
    for _ in range(44):
        p=(low+high)/2
        vec=np.array([p]+[(1-p)/(arity-1)]*(arity-1))
        if entropy(vec)>goal: low=p
        else: high=p
    p=(low+high)/2
    q=np.full((len(y),arity),(1-p)/(arity-1))
    q[np.arange(len(y)),y]=p
    return q

def select_rows(y, benefit):
    first=np.arange(16)
    take=[]
    for c in np.unique(y[first]):
        g=np.flatnonzero(y==c)
        take.extend(g[np.argsort(-benefit[g],kind="stable")[:(y[first]==c).sum()]])
    # The eight current examples repeated when replay is empty keep their position strata.
    # Assign selected rows of each class to that class's original slots.
    result=first.copy()
    take=np.asarray(take)
    for c in np.unique(y[first]):
        result[y[first]==c]=take[y[take]==c]
    return result

class Lesson:
    def __init__(self,world,k,cap,status,temp,smooth):
        self.world,self.k,self.temp,self.smooth=world,k,temp,smooth
        r=rng("lesson",world.panel,world.life,k,cap,status)
        n=len(world.data["alumno",k].ly)
        self.pool=r.permutation(n)[:12*24].reshape(12,24)
        self.draw=r.random((12,8))
        self.retain=r.random(192)
        others=r.permutation([d for d in range(4) if d!=k]).tolist()
        self.visits=[world.visit("alumno",a,"interference",k,i) for i,a in enumerate(others+others[:1])]
        self.foreign_domains=others+others[:1]
        self.cache={}
    def teach(self,snapshot,teacher,selection,signal,schedule=None,family="alumno"):
        w,k=self.world,self.k
        d=w.data[family,k]
        m=Learner.restore(snapshot)
        tag=m.router.resolve(k,d.signature,False)
        arity=ARITY[k]
        curves=[w.weight(m,family,k)]
        order=[]
        sent_entropy=[]
        guards=np.eye(16)
        for t,pool in enumerate(self.pool):
            x,y=d.lx[pool],d.ly[pool]
            if schedule is not None:
                chosen=schedule[t]
            elif selection=="adaptive":
                uq=probabilities(logits(curves[-1],x,k),self.temp)
                tq=probabilities(teacher["lesson_logits"][pool],self.temp)
                ix=np.arange(len(pool))
                chosen=select_rows(y,tq[ix,y]-uq[ix,y])
            else:
                chosen=np.arange(16)
            order.append(chosen)
            raw=pool[chosen]
            sx,sy=d.lx[raw],d.ly[raw]
            hard=CODES[arity][sy]
            target=hard
            if signal in ("prob","perm"):
                q=probabilities(teacher["lesson_logits"][raw],self.temp)
                if signal=="perm": q=np.roll(q,1,axis=1)
                target=.65*hard+.35*(q@CODES[arity])
                sent_entropy.append(float(entropy(q).mean()))
            elif signal=="smooth":
                q=smooth_distribution(sy,arity,self.smooth)
                target=.65*hard+.35*(q@CODES[arity])
                sent_entropy.append(float(entropy(q).mean()))
            if m.rows:
                drawn=[m.rows[int(u*len(m.rows))] for u in self.draw[t]]
                rx,ry,rt=map(np.asarray,zip(*drawn,strict=True))
            else:
                rx,ry,rt=sx[:8],hard[:8],np.full(8,tag)
            m.body.update(tag,sx,target,rx,ry,rt,guards)
            curves.append(w.weight(m,family,k))
        order=np.asarray(order)
        rows=np.take_along_axis(self.pool,order,axis=1)
        visit=Visit(w.tasks[k],k,d.signature,None,None,d.lx[rows],CODES[arity][d.ly[rows]],self.draw,self.retain,[])
        m.retain(visit,tag)
        return dict(snap=m.snapshot(),curve=np.stack(curves),order=order,
                    sent_entropy=float(np.mean(sent_entropy)) if sent_entropy else None)

def withdraw(snapshot,world,visits):
    # The interface deliberately admits only a standard student checkpoint and native visits.
    m=Learner.restore(snapshot)
    world_states=[world.world_weights(m)]
    events=[]
    for tick,v in enumerate(visits,10):
        event=m.encounter(v,tick,"inferred",policy(),False)
        events.append([event["tag"],event["plan"],event["parameters"]])
        world_states.append(world.world_weights(m))
    return np.stack(world_states),m.snapshot(),events

def episode(world,k,cap,status,snapshot,alternate,donors,temp,smooth):
    pupil=Learner.restore(snapshot)
    conf=assign(world,k,cap,status,pupil,donors)
    lesson=Lesson(world,k,cap,status,temp,smooth)
    refs={}
    uid=conf["random"]
    teacher=donors[uid] if uid is not None else None
    def hard(j):
        if j not in refs:
            refs[j]=lesson.teach(snapshot,donors[j],"adaptive","hard")
        return refs[j]
    labels=lesson.teach(snapshot,None,"uniform","hard")
    branches=[labels]
    if teacher is None:
        branches*=len(ARMS)
    else:
        adaptive=hard(uid)
        combined={}
        def joint(j):
            if j not in combined:
                combined[j]=lesson.teach(snapshot,donors[j],"adaptive","prob",hard(j)["order"])
            return combined[j]
        other=lesson.teach(alternate,teacher,"adaptive","hard",family="externo")
        pair=conf["pair"]
        branches.extend([
            lesson.teach(snapshot,teacher,"uniform","prob",labels["order"]),adaptive,joint(uid),
            lesson.teach(snapshot,teacher,"adaptive","prob"),
            lesson.teach(snapshot,None,"uniform","smooth",adaptive["order"]),
            lesson.teach(snapshot,teacher,"uniform","perm",adaptive["order"]),
            lesson.teach(snapshot,None,"uniform","hard",other["order"]),
            joint(pair[0]) if pair else joint(uid),joint(pair[1]) if pair else joint(uid)])
    d=world.data["alumno",k]
    initial=world.world_weights(pupil)
    outcomes={}
    def after(b):
        key=id(b)
        if key not in outcomes: outcomes[key]=withdraw(b["snap"],world,lesson.visits)
        return outcomes[key]
    trajectories=[np.concatenate([initial[None],after(b)[0]]) for b in branches]
    states=dict(initial=snapshot,immediate=[b["snap"] for b in branches],final=[after(b)[1] for b in branches],
                events=[after(b)[2] for b in branches])
    public=dict(k=k,capacity=cap,status=status,assignment=conf,interference=lesson.foreign_domains,
                parameters=body_parameters(pupil.body),initial_replay=len(pupil.rows),
                sent_entropy=[b["sent_entropy"] for b in branches])
    arrays=dict(curve=np.stack([b["curve"] for b in branches]),world=np.stack(trajectories),
                pool=d.lids[lesson.pool],order=np.stack([b["order"] for b in branches]).astype("u1"))
    return public,arrays,states

def simulate(job):
    panel,life=job
    output=unit("traces",panel,life)
    arrays=output.with_suffix(".npz")
    if output.exists():
        if load_json(output)["array_sha"]!=sha(arrays): raise ValueError("Trace integrity failure")
        return
    clock,cpu=perf_counter(),process_time()
    w=World(panel,life)
    if panel==PILOT:
        temp=1.
        smooth=[.55*np.log(a) for a in ARITY]
    else:
        cfg=load_json(OUT/"choice.json")
        temp,smooth=cfg["temperature"],cfg["entropy"]
    info,examined,store,all_states,teacher_info,teacher_states=[],[],{},[],[],[]
    prep=0.
    parents={(cap,kind):w.parent(cap,kind) for cap in (1,2) for kind in ("alumno","externo")}
    for k in range(4):
        timer=perf_counter()
        donors=mentors(w,k)
        prep+=perf_counter()-timer
        teacher_states.extend([v["snapshot"] for v in donors])
        teacher_info.append([{key:v[key] for key in ("id","family","qual","grid")} for v in donors])
        for cap in (1,2):
            for status in ("nuevo","lesionado"):
                a,evidence=w.pupil(k,cap,"alumno",parents[cap,"alumno"] if status=="lesionado" else None)
                examined.append(dict(k=k,capacity=cap,status=status,eligible=a is not None,**evidence))
                if a is None: continue
                alternate,_=w.pupil(k,cap,"externo",parents[cap,"externo"] if status=="lesionado" else None)
                if alternate is None: raise ValueError("Missing alternate curriculum pupil")
                pub,arr,states=episode(w,k,cap,status,a,alternate,donors,temp,smooth[k])
                pub["evidence"]=evidence
                info.append(pub)
                all_states.append(states)
                for name,val in arr.items(): store.setdefault(name,[]).append(val)
    raw=json.dumps(dict(teachers=teacher_states,students=all_states),allow_nan=False,separators=(",",":")).encode()
    npz(arrays,**{s:np.stack(v) for s,v in store.items()},checkpoints=np.frombuffer(raw,"u1"))
    save_json(output,dict(panel=panel,life=life,tasks=w.tasks,arms=ARMS,times=TIMES,cases=info,
        examined=examined,teachers=teacher_info,array_sha=sha(arrays),cpu_s=process_time()-cpu,
        wall_s=perf_counter()-clock,teacher_body_wall_s=prep))
