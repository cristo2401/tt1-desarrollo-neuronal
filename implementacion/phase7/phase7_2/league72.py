"""Paired two-player leagues with frozen round opponents and a private uniform FIFO archive."""
from time import perf_counter,process_time
import resource
import numpy as np
from arena72 import freeze, play, ticket
from learner71 import Life
from base72 import (OUT,ARMS,BLOCKS,LENGTH,WINDOW,unit,block_file,seed,newborn,digest,
                    save_json,load_json,worker_lock,seal,verify)


def schedule(panel,i,b,member):
    rng=np.random.default_rng(seed("calendario",panel,i,b,member))
    historical=set(map(int,rng.choice(LENGTH//2,LENGTH//4,replace=False)))
    slots=[]
    for j in range(LENGTH//2):
        old=j in historical
        prior=int(rng.integers(max(0,b-WINDOW),b)) if old and b else b
        slots.extend([(old,prior)]*2)
    return slots


def warm_rival(i,j,episode):
    if episode<4:
        return "azar"
    return "patrulla_N" if (i+j)%2==0 else "patrulla_S"


def train_episode(models,opps,batch,struct,held_factory=None):
    clock=process_time()
    margins,tapes,traces=play([freeze(m) for m in models],opps,batch,record=True,held_factory=held_factory)
    sim=process_time()-clock
    clock=process_time()
    records=[]
    for m,trace,v,t in zip(models,traces,margins,tapes,strict=True):
        update=m.update(trace,structure=struct)
        action=update["decision"]
        records.append(dict(tape=t.tobytes().hex(),reward=int(v),branch=action and [action["op"],action["removal"],action["protect"]],
                            resident=update["resident"],archived=update["archived"],parameters=update["total_parameters"],
                            age=update["age"],mean_action_p=update["mean_action_probability"]))
    return records,sim,process_time()-clock


def warm(home,panel,i):
    path=home/"educacion.json"
    if path.exists():
        return load_json(path)
    models=[newborn(1+(i+j)%2,seed("nacimiento",panel,i,j)) for j in (0,1)]
    initial=[digest(m.snapshot()) for m in models]
    games=[]
    sim=update=0.
    for e in range(16):
        opps=[warm_rival(i,j,e) for j in (0,1)]
        batch=[ticket(panel,i,"educacion_"+str(j),e//2,e%2) for j in (0,1)]
        row,a,d=train_episode(models,opps,batch,True)
        games.append(row)
        sim+=a
        update+=d
    state=[m.snapshot() for m in models]
    save_json(path,dict(panel=panel,league=i,birth=initial,states=state,views=[freeze(m) for m in models],
                        games=games,sim_s=sim,update_s=update))
    return load_json(path)


def league_block(panel,i,arm,b,current,history):
    models=[Life.restore(s) for s in current]
    slots=[schedule(panel,i,b,j) for j in (0,1)]
    start_hash=digest(current)
    games=[]
    cpu=process_time()
    sim=update=0.
    for k in range(LENGTH):
        ids=[slots[j][k][1] if arm.endswith("archivo") else b for j in (0,1)]
        rivals=[history[v][1-j] for j,v in enumerate(ids)]
        batch=[ticket(panel,i,"liga_"+str(j),(b*LENGTH+k)//2,k%2) for j in (0,1)]
        row,a,d=train_episode(models,rivals,batch,arm.startswith("din"))
        for j,r in enumerate(row):
            r.update(checkpoint=ids[j],opponent_sha=digest(rivals[j]),history_slot=bool(slots[j][k][0]))
        games.append(row)
        sim+=a
        update+=d
    return dict(before=start_hash,states=[m.snapshot() for m in models],views=[freeze(m) for m in models],
                games=games,sim_s=sim,update_s=update,cpu_s=process_time()-cpu,
                fifo_for_next=list(range(max(0,b+1-WINDOW),b+1)))


def fit(job):
    panel,i=job
    home=unit(panel,i)
    done=home/"entrenamiento_sello.json"
    with worker_lock(home/"entrenamiento.lock"):
        if done.exists():
            verify(done)
            return
        started=perf_counter()
        common=warm(home,panel,i)
        files=[home/"educacion.json"]
        arms=ARMS if panel!="referencias" else ("din_reciente",)
        for arm in arms:
            current=common["states"]
            hist={0:common["views"]}
            for b in range(BLOCKS):
                path=block_file(home,arm,b+1)
                if path.exists():
                    record=load_json(path)
                    if record["before"]!=digest(current):
                        raise ValueError("checkpoint de liga ajeno a la cadena")
                else:
                    record=league_block(panel,i,arm,b,current,hist)
                    save_json(path,record)
                current=record["states"]
                hist[b+1]=record["views"]
                hist={n:v for n,v in hist.items() if n>=max(0,b+1-WINDOW)}
                files.append(path)
        meta=home/"coste.json"
        save_json(meta,dict(seconds=perf_counter()-started,process_peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                            blocks=BLOCKS,episodes_per_actor=BLOCKS*LENGTH,arms=list(arms)))
        seal(done,[*files,meta])


def checkpoint(panel,i,arm,b):
    home=unit(panel,i)
    return load_json(block_file(home,arm,b) if b else home/"educacion.json")
