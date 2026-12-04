"""Twin experiments and independent two-player latest-opponent leagues, in matched vectorized groups."""
from time import perf_counter, process_time
import numpy as np
from arena72 import freeze
from design_r1 import (CUTS, GROUP, PAIRS, WARM, TWINS, LEAGUE_ARMS, OUT, ticket, path, seed,
                    digest, save_json, load_json, worker_lock)
from games_r1 import match, points
from development_r1 import PlayerR1, commit, features, physical, proposal

def names(key, role):
    i,j = key
    if role=="A":
        return ("patrulla_N","patrulla_S")[(i+j)%2]
    return ("alternante","seguidor")[(i+j)%2]

def practice(game,panel,keys,models,rivals,stream,e,mode):
    batch = [ticket(game,panel,i,j,stream,e//2,e%2) for i,j in keys]
    return match(game,[freeze(m) for m in models],rivals,batch,mode,True)[1]

def evaluate(game,panel,keys,models,stream):
    """Score on held maps and both seats. A/B and official competition have distinct columns."""
    left,right,tickets=[],[],[]
    count=2*PAIRS
    for key,m in zip(keys,models,strict=True):
        v=freeze(m)
        i,j=key
        roles=("A","B") if game=="morpho" else ("mixta",)
        for role in roles:
            for pair in range(PAIRS):
                for seat in (0,1):
                    left.append(v)
                    right.append(names(key,role) if game=="morpho" else "referencia")
                    tickets.append(ticket(game,panel,i,j,stream+"_"+role,pair,seat))
    margin,_,stats=match(game,left,right,tickets,"mixta")
    if game=="morpho":
        by_role=points(margin).reshape(len(keys),2,count).mean(-1)
        return np.column_stack((by_role,by_role.mean(1)))
    by_role=stats.reshape(len(keys),count,4).sum(1)
    return np.column_stack((100.*by_role[:,:2]/by_role[:,2:],points(margin).reshape(-1,count).mean(1)))

def serialize_trace(trace):
    return {k:v.tolist() for k,v in trace.items()}

def seed_models(game,panel,first,kind):
    keys=[(i,j) for i in range(first,first+GROUP) for j in (0,1)]
    models=[PlayerR1(1+(i+j)%2,seed(game,panel,kind,i,j,"nacer")) for i,j in keys]
    newborn=evaluate(game,panel,keys,models,kind+"_juicio")
    a_rivals=[names(k,"A") if game=="morpho" else "azar" for k in keys]
    # Different history of structural opportunities gives pre-existing variation in free slots.
    for e in range(WARM):
        traces=practice(game,panel,keys,models,a_rivals,kind+"_educar",e,"A")
        for (i,_),m,t in zip(keys,models,traces,strict=True):
            if e==3 or (i%2==0 and (e+1)%4==0):
                review=proposal(m,t)
                commit(m,t,review,"r13")
            else:
                m.practice(t)
    anchor=evaluate(game,panel,keys,models,kind+"_juicio")
    qualify=evaluate(game,panel,keys,models,kind+"_clasificar")[:,0]
    offset=(first//GROUP%4)*16 if kind=="gemelos" else 0
    peers=None
    for e in range(offset+3):
        if e%8==0:
            views=[freeze(m) for m in models]
            peers=[views[r^1] for r in range(len(keys))]
        if e>=offset:
            rivals=[names(k,"B") for k in keys] if game=="morpho" else peers
        else:
            rivals=peers
        traces=practice(game,panel,keys,models,rivals,kind+"_aproximar",e,"B")
        for (i,j),m,t in zip(keys,models,traces,strict=True):
            if e<offset and e%16==3:
                review=proposal(m,t)
                commit(m,t,review,("reusar","r13","gradual")[(i+j+e//16)%3])
            else:
                m.practice(t)
    if game=="morpho":
        rivals=[names(k,"B") for k in keys]
    else:
        rivals=peers
    et=offset+3
    final_trace=practice(game,panel,keys,models,rivals,kind+"_aproximar",et,"B")
    return keys,models,final_trace,anchor,newborn,qualify

def study(job):
    kind,game,panel,first=job
    dest=path(kind,game,panel,first)
    with worker_lock(dest.with_suffix(".lock")):
        if dest.exists():
            load_json(dest)
            return
        clock, cpu=perf_counter(),process_time()
        keys,parents,traces,anchors,newborn,qualify=seed_models(game,panel,first,kind)
        isolated=kind=="gemelos"
        arms=TWINS if isolated else LEAGUE_ARMS
        frozen=None
        if not isolated:
            from trigger_r1 import Frozen
            frozen=Frozen(load_json(OUT/"controlador.json"))
        models=[]
        cases=[]
        for idx,(key,parent,t) in enumerate(zip(keys,parents,traces,strict=True)):
            before=parent.snapshot()
            rev=proposal(parent,t)
            x=features(parent,t,rev)
            row=dict(league=key[0],member=key[1],anchor=anchors[idx].tolist(),pre=before,
                     newborn=newborn[idx].tolist(),qualify=float(qualify[idx]),pre_sha=digest(before),trace=serialize_trace(t),features=x.tolist(),actions={})
            for arm in arms:
                m=parent.clone()
                chosen=frozen.choose(x) if arm=="aprendido" else arm
                ledger=commit(m,t,rev,chosen)
                row["actions"][arm]=dict(events=[ledger],scores=[],costs=[],body_sum=0,reference_sum=0,matched_episodes=0,end=None)
                models.append(m)
            cases.append(row)
        n=len(arms)
        many_keys=[key for key in keys for _ in arms]
        # In isolation replay a common frozen rival. End-to-end each league refreshes its own peer.
        common_peers=[freeze(parents[k^1]) for k in range(len(keys))]
        for e in range(65):
            if e in CUTS:
                scores=evaluate(game,panel,many_keys,models,kind+"_juicio")
                for idx,(m,score) in enumerate(zip(models,scores,strict=True)):
                    arm=arms[idx%n]
                    row=cases[idx//n]["actions"][arm]
                    row["scores"].append(score.tolist())
                    row["costs"].append(physical(m))
            if e==64:
                break
            if e%8==0:
                if isolated:
                    rivals=[common_peers[k] for k in range(len(keys)) for _ in arms]
                else:
                    rivals=[freeze(models[((idx//n)^1)*n+idx%n]) for idx in range(len(models))]
            traces=practice(game,panel,many_keys,models,rivals,kind+"_continuar",e,"B")
            for idx,(m,t) in enumerate(zip(models,traces,strict=True)):
                # The comparison changes one decision in twins; the league repeats it four times.
                row=cases[idx//n]["actions"][arms[idx%n]]
                cost=physical(m)
                row["body_sum"]+=cost["total"]
                row["reference_sum"]+=cost["transition"]
                row["matched_episodes"]+=1
                if not isolated and e+1 in (16,32,48):
                    review=proposal(m,t)
                    x=features(m,t,review)
                    arm=arms[idx%n]
                    chosen=frozen.choose(x) if arm=="aprendido" else arm
                    event=commit(m,t,review,chosen)
                    event["features"]=x.tolist()
                    cases[idx//n]["actions"][arm]["events"].append(event)
                else:
                    m.practice(t)
        for idx,m in enumerate(models):
            row=cases[idx//n]["actions"][arms[idx%n]]
            row["end"]=m.snapshot()
        save_json(dest,dict(kind=kind,game=game,panel=panel,first=first,rows=cases,
                            cuts=list(CUTS),wall_s=perf_counter()-clock,cpu_s=process_time()-cpu,
                            controller_sha=digest(frozen.spec) if frozen else None))
