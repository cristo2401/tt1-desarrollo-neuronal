"""Resume only native pupils. The isolated execution scope can read neither instructors nor exam data."""
from contextlib import contextmanager
from contextvars import ContextVar
import json
from pathlib import Path
import sys
from time import perf_counter,process_time
import numpy as np
from base63 import OUT,unit,npz
from calendar63 import ARMS,anatomy,event_record
from ecology63 import Environment,interference,novel_maps,stream_spec,transfer_visit
from experiment import sha
from lesions import read_student
from life53 import Learner
from neurodev_galaxy2.durability import load_json,save_json
from risk53 import policy
from sensors63 import path as sensor_path

D_TIMES=("previo","estructura","16","32","64","192")
_access=ContextVar("phase63_autonomous_inputs",default=None)
_hook_set=False

def _audit(event,args):
    active=_access.get()
    if active is None or event!="open" or not isinstance(args[0],(str,bytes)): return
    value=Path(args[0].decode() if isinstance(args[0],bytes) else args[0])
    if not value.is_absolute(): value=value.absolute()
    if value.is_relative_to(OUT):
        allowed,seen=active
        if value not in allowed:
            raise PermissionError(f"Input outside detached pupil interface: {value.name}")
        seen.add(value)

@contextmanager
def isolated(panel,life):
    global _hook_set
    if not _hook_set:
        sys.addaudithook(_audit)
        _hook_set=True
    allowed={unit("detached",panel,life,s) for s in (".npz",".json")}
    allowed.update(sensor_path(panel,life,k,"alumno",r) for k in range(4) for r in ("experience","lesson"))
    seen=set()
    token=_access.set((allowed,seen))
    try: yield seen
    finally: _access.reset(token)

def learn_novel(snapshot,world,k,spec,maps,age):
    weights=[];world_after=[];events=[];ends=[]
    for mapping in maps:
        m=read_student(snapshot)
        start=world.weight(m,"alumno",k)
        visit=transfer_visit(world,k,spec,mapping)
        event=m.encounter(visit,age,"inferred",policy(),True)
        weights.append(np.stack([start,np.asarray(event["arrival"]),*(np.asarray(event["steps"][s]) for s in ("1","2","4","12"))]))
        world_after.append(world.world_weights(m))
        events.append(event_record(event,m,m.router.resolve(k,visit.signature,False)))
        ends.append(m.snapshot())
    return np.stack(weights),np.stack(world_after),events,ends

def follow(snapshot,world,k,stream,maps,age):
    m=read_student(snapshot)
    tag=m.router.resolve(k,world.data["alumno",k].signature,False)
    start=anatomy(m,tag)
    weights=[world.world_weights(m)]
    events=[]
    for offset,visit in enumerate(interference(world,k,stream)):
        ev=m.encounter(visit,age+3+offset,"inferred",policy(),False)
        weights.append(world.world_weights(m))
        events.append(event_record(ev,m,tag))
    final=m.snapshot()
    novel,after,actions,ends=learn_novel(final,world,k,stream,maps,age+7)
    same=start["route"] is not None and events[-1]["route"]==start["route"]
    return dict(world=np.stack(weights),novel=novel,after=after),dict(initial=start,events=events,
                same=same,novel_events=actions),dict(delayed=final,after=ends)

def compute(panel,life):
    path=unit("detached",panel,life)
    manifest=load_json(path)
    assert manifest["sha"]==sha(path.with_suffix(".npz")) and list(ARMS)==manifest["arms"]
    with np.load(path.with_suffix(".npz"),allow_pickle=False) as f:
        snapshots=json.loads(f["checkpoints"].tobytes())
    world=Environment(panel,life,student_only=True)
    maps=[novel_maps(world,k) for k in range(4)]
    stored_maps=np.full((4,2,max(m.shape[1] for m in maps)),-1,dtype=int)
    for k,mapping in enumerate(maps): stored_maps[k,:,:mapping.shape[1]]=mapping
    arrays={k:[] for k in ("world","novel","after","scratch","d_support","d_bank","d_current")}
    records,checkpoints=[],[]
    for c,twins in zip(manifest["cases"],snapshots,strict=True):
        k,cap,status=c["k"],c["cap"],c["status"]
        spec=stream_spec(world,k,cap,status)
        scratch=learn_novel(Learner("paired",cap).snapshot(),world,k,spec,maps[k],0)[0]
        arrays["scratch"].append(scratch)
        rows={s:[] for s in ("world","novel","after")}; logs=[]; cases=[]
        reused={}
        for snapshot in twins:
            ident=json.dumps(snapshot,separators=(",",":"))
            if ident not in reused: reused[ident]=follow(snapshot,world,k,spec,maps[k],c["age"])
            numbers,log,state=reused[ident]
            for key in rows: rows[key].append(numbers[key])
            logs.append(log);cases.append(state)
        for key,v in rows.items(): arrays[key].append(np.stack(v))
        for key in ("d_support","d_bank","d_current"): arrays[key].append(world.data["alumno",k].lids[spec[key]])
        records.append(dict(**c,arms=logs,other_domains=spec["others"]))
        checkpoints.append(cases)
    raw=json.dumps(checkpoints,separators=(",",":"),allow_nan=False).encode()
    return dict(cases=records,tasks=world.tasks),dict(**{s:np.stack(v) for s,v in arrays.items()},
                            maps=stored_maps,checkpoints=np.frombuffer(raw,"u1"))

def simulate(job):
    p,i=job; dest=unit("autonomy",p,i)
    if dest.exists():
        assert load_json(dest)["sha"]==sha(dest.with_suffix(".npz"));return
    clock,cpu=perf_counter(),process_time()
    with isolated(p,i) as seen:
        meta,arr=compute(p,i)
    npz(dest.with_suffix(".npz"),**arr)
    save_json(dest,dict(**meta,panel=p,life=i,read_files=sorted(str(x.relative_to(OUT)) for x in seen),
                       wall_s=perf_counter()-clock,cpu_s=process_time()-cpu,sha=sha(dest.with_suffix(".npz"))))
