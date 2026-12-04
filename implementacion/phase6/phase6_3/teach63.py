"""Run actual R13 development and charge only the predictions requested of a donor."""
import json
from time import perf_counter, process_time
import numpy as np
from base63 import npz,unit
from calendar63 import ARMS,TYPES,anatomy,choose,correct_confidence,mask
from ecology63 import Environment,stream_spec,teachers
from ecology62 import assign,logits
from anatomy53 import CODES,padded_memory,select
from experiment import sha
from life53 import Learner,Visit
from neurodev_galaxy2.durability import load_json,save_json
from risk53 import policy
from sensors53 import ARITY

class MentorService:
    def __init__(self,world,k,donor):
        self.world,self.k,self.donor=world,k,donor
        self.calls=[]
    def predict(self,indices,step,rail):
        if self.donor is None: raise RuntimeError("No qualified mentor")
        family=self.donor["family"]
        d=self.world.data[family,self.k]
        ids=d.lids[indices].copy()
        self.calls.append((step,rail,ids))
        return logits(self.donor["weights"],d.lx[indices],self.k)

def teach(world,k,cap,status,initial,spec,arm,donor,age):
    m=Learner.restore(initial)
    d=world.data["alumno",k]
    code=CODES[ARITY[k]]
    service=MentorService(world,k,donor)
    consult=mask(arm,spec) if donor is not None else np.zeros((6,2),bool)
    order=np.empty((6,2,8),dtype="i1")
    curve=[world.weight(m,"alumno",k)]
    events=[]
    for j,s in enumerate(spec["support"]):
        tick=age+j
        tag=m.router.resolve(k,d.signature,True)
        memory=padded_memory(m.rows,tick%2)
        plan=select(m.body.heads[tick%2],tick,tag,memory,d.lx[s],code[d.ly[s],tick%2],m.method,policy())
        guard=m.body.commit(plan,tag,tick,memory)
        events.append(dict(tag=tag,plan=plan.pack(),**anatomy(m,tag)))
        batches=[]
        for t in (2*j,2*j+1):
            for rail,group in enumerate(spec["groups"][t]):
                y=d.ly[group]
                if arm=="aleatorio":
                    take=np.arange(8)
                else:
                    p=correct_confidence(logits(m.readout(tag),d.lx[group],k),y)
                    score=-p
                    if consult[t,rail]:
                        score=correct_confidence(service.predict(group,t,rail),y)-p
                    take=choose(y,score)
                order[t,rail]=take
            ix=np.take_along_axis(spec["groups"][t],order[t],axis=1).ravel()
            x,y=d.lx[ix],code[d.ly[ix]]
            if m.rows:
                drawn=[m.rows[int(u*len(m.rows))] for u in spec["draw"][t]]
                rx,ry,rt=map(np.asarray,zip(*drawn,strict=True))
            else:
                rx,ry,rt=x[:8],y[:8],np.full(8,tag)
            m.body.update(tag,x,y,rx,ry,rt,guard)
            batches.append(ix)
            curve.append(world.weight(m,"alumno",k))
        b=np.stack(batches)
        m.retain(Visit(world.tasks[k],k,d.signature,d.lx[s],code[d.ly[s]],d.lx[b],code[d.ly[b]],
                       spec["draw"][2*j:2*j+2],spec["reservoir"][j],d.lids[s].tolist()),tag)
    queries=np.full((6,2,12),-1,dtype="i8")
    for step,rail,ids in service.calls:
        assert (queries[step,rail]==-1).all()
        queries[step,rail]=ids
    assert (queries>=0).sum()==12*consult.sum()
    return m.snapshot(),dict(curve=np.stack(curve),order=order,query=queries),events

def generate(job):
    panel,life=job
    public=unit("teaching",panel,life)
    which=("teaching","detached","vault")
    if public.exists():
        for group in which:
            p=unit(group,panel,life)
            assert load_json(p)["sha"]==sha(p.with_suffix(".npz"))
        return
    clock,cpu=perf_counter(),process_time()
    world=Environment(panel,life)
    parents={cap:world.parent(cap,"alumno") for cap in (1,2)}
    rows,manifest,examined=[],[],[]
    starts,ends,teachers_vault,donor_stats=[],[],[],[]
    arrays={key:[] for key in ("curve","order","query","pool","support")}
    for k in range(4):
        donors=teachers(world,k)
        teachers_vault.append([t["checkpoint"] for t in donors])
        donor_stats.append([{key:t[key] for key in ("id","family","qual","n_qual","n_match")} for t in donors])
        for cap in (1,2):
            for status in TYPES:
                start,evidence=world.pupil(k,cap,"alumno",parents[cap] if status=="lesionado" else None)
                examined.append(dict(k=k,cap=cap,status=status,eligible=start is not None,**evidence))
                if start is None: continue
                age=1 if status=="nuevo" else 10
                binding=assign(world,k,cap,status,Learner.restore(start),donors)
                who=binding["random"]
                donor=donors[who] if who is not None else None
                spec=stream_spec(world,k,cap,status)
                stages={};ending=[];events=[];buf={s:[] for s in ("curve","order","query")}
                for arm in ARMS:
                    effective="autonomo" if donor is None and arm!="aleatorio" else arm
                    if effective not in stages:
                        stages[effective]=teach(world,k,cap,status,start,spec,effective,donor,age)
                    snap,arr,log=stages[effective]
                    ending.append(snap); events.append(log)
                    for s in buf: buf[s].append(arr[s])
                for s,v in buf.items(): arrays[s].append(np.stack(v))
                bank=world.data["alumno",k]
                arrays["pool"].append(bank.lids[spec["groups"]])
                arrays["support"].append(bank.lids[spec["support"]])
                key=dict(k=k,cap=cap,status=status,age=age)
                manifest.append(key)
                rows.append(dict(**key,evidence=evidence,assignment=binding,events=events,
                                 initial=anatomy(Learner.restore(start),evidence["tag"])))
                starts.append(start);ends.append(ending)
    def snapshots(group,payload,meta):
        path=unit(group,panel,life)
        raw=json.dumps(payload,separators=(",",":"),allow_nan=False).encode()
        npz(path.with_suffix(".npz"),checkpoints=np.frombuffer(raw,"u1"))
        save_json(path,dict(**meta,sha=sha(path.with_suffix(".npz"))))
    snapshots("vault",dict(donors=teachers_vault,starts=starts,parents=parents),dict(n=len(rows)))
    snapshots("detached",ends,dict(panel=panel,life=life,cases=manifest,arms=ARMS))
    npz(public.with_suffix(".npz"),**{key:np.stack(v) for key,v in arrays.items()})
    save_json(public,dict(panel=panel,life=life,tasks=world.tasks,examined=examined,cases=rows,
             donors=donor_stats,cpu_s=process_time()-cpu,wall_s=perf_counter()-clock,sha=sha(public.with_suffix(".npz"))))
