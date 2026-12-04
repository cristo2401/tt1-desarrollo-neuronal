"""Rebuild league states, replay frozen exams, independently arbitrate practice tapes and quantify archive use."""
from collections import Counter,defaultdict
from functools import lru_cache
from time import perf_counter
import numpy as np
from base72 import (OUT,ARMS,PANELS,unit,seed,digest,newborn,parallel,worker_lock,verify,seal,save_json,load_json)
from arena72 import freeze, View, field, tickets, ticket
from arena70 import Layout
from world71 import PublicReader, Opponent, view_seats
from learner71 import Life, COMPASS, distribution
from league72 import train_episode, warm_rival, league_block, checkpoint, schedule
from judge72 import descriptions,evaluate
from extension72 import target_family, probe_agents, intervention


def independent_tapes(entries):
    """Integer cell identifiers and a precomputed adjacency table; the Arena.step function is never called."""
    worlds,wr=np.unique(np.array([v.world for v,_,_ in entries],np.uint64),return_inverse=True)
    layout=Layout.seeded(worlds)
    size=layout.walls.shape[1]
    squares=np.arange(size*size)
    row,col=divmod(squares,size)
    nxt=np.empty((len(worlds),size*size,4),np.int16)
    for a,(dy,dx) in enumerate(((-1,0),(0,1),(1,0),(0,-1))):
        y,x=row+dy,col+dx
        target=np.clip(y,0,size-1)*size+np.clip(x,0,size-1)
        valid=(y>=0)&(x>=0)&(y<size)&(x<size)&~layout.walls.reshape(-1,size*size)[:,target]
        nxt[:,:,a]=np.where(valid,target,squares)
    pos=(layout.starts[...,0]*size+layout.starts[...,1])[wr]
    stock=layout.pulses[0].reshape(-1,size*size)[wr].copy()
    slot=np.array([v.seat for v,_,_ in entries])
    codes=np.array([np.frombuffer(bytes.fromhex(t),dtype=np.uint8) for _,t,_ in entries])
    assert codes.shape==(len(entries),40) and (codes<16).all()
    rows=np.arange(len(entries))
    scores=np.zeros_like(pos,dtype=int)
    for t,code in enumerate(codes.T,1):
        a,b=code%4,code//4
        wanted=nxt[wr[:,None],pos,np.column_stack((np.where(slot,b,a),np.where(slot,a,b)))]
        collision=wanted[:,0]==wanted[:,1]
        swap=(wanted==pos[:,::-1]).all(1)
        pos=np.where((collision|swap)[:,None],pos,wanted)
        scores+=stock[rows[:,None],pos]
        stock[rows[:,None],pos]=False
        stock|=layout.pulses[t].reshape(-1,size*size)[wr]
    assert np.array_equal(scores[rows,slot]-scores[rows,1-slot],[d for _,_,d in entries])


@lru_cache(maxsize=1)
def public_features():
    seats=tickets("auditoria_publica",0,"historiales",4)
    arena=field(seats,"normal")
    idx=np.array([v.seat for v in seats])
    own=Opponent("recolector",[v.actor for v in seats])
    other=Opponent("patrulla_N",[v.rival for v in seats])
    reader=PublicReader(len(seats))
    features=[]
    sig=np.zeros((len(seats),4))
    for t in range(40):
        both=arena.observe()
        local=view_seats(both,idx)
        features.append(reader.read(local))
        if t==7:
            sig=reader.signature().copy()
        a,b=own.choose(local),other.choose(view_seats(both,1-idx))
        arena.step(np.column_stack((np.where(idx,b,a),np.where(idx,a,b))))
    return np.array(features),sig


def behavior(policy):
    x,sig=public_features()
    w,p,initial,_=View(policy).views()
    slots=np.full(x.shape[:2],initial)
    if len(w)>1:
        slots[7:]=np.abs(sig[:,None]-p).sum(2).argmin(1)
    z=np.einsum("tni,tnij->tnj",x,w[slots])+x[:,:,1,None]
    return distribution(z,COMPASS)


def replay_core(panel,i):
    home=unit(panel,i)
    verify(home/"entrenamiento_sello.json")
    edu=load_json(home/"educacion.json")
    models=[newborn(1+(i+j)%2,seed("nacimiento",panel,i,j)) for j in (0,1)]
    assert [digest(m.snapshot()) for m in models]==edu["birth"]
    tapes=[]
    for e in range(16):
        batch=[ticket(panel,i,"educacion_"+str(j),e//2,e%2) for j in (0,1)]
        records,_,_=train_episode(models,[warm_rival(i,j,e) for j in (0,1)],batch,True)
        assert records==edu["games"][e]
        tapes.extend([(v,r["tape"],r["reward"]) for v,r in zip(batch,records,strict=True)])
    assert [m.snapshot() for m in models]==edu["states"]
    output={}
    arms=("din_reciente",) if panel=="referencias" else ARMS
    for arm in arms:
        hist={0:edu["views"]}
        chances={0:[behavior(v) for v in edu["views"]]}
        current=edu["states"]
        ct=Counter()
        tv=[]
        ages=[]
        for b in range(12):
            desired=checkpoint(panel,i,arm,b+1)
            actual=league_block(panel,i,arm,b,current,hist)
            for k in ("before","states","views","games","fifo_for_next"):
                assert actual[k]==desired[k],(panel,i,arm,b,k)
            ct["cpu_s"]+=desired["cpu_s"]
            ct["sim_s"]+=desired["sim_s"]
            ct["update_s"]+=desired["update_s"]
            for e,records in enumerate(actual["games"]):
                for j,r in enumerate(records):
                    k=r["checkpoint"]
                    old_slot,draw=schedule(panel,i,b,j)[e]
                    assert r["history_slot"]==old_slot and k==(draw if arm.endswith("archivo") else b)
                    assert r["opponent_sha"]==digest(hist[k][1-j])
                    assert not (k!=b and (not arm.endswith("archivo") or not r["history_slot"]))
                    assert max(0,b-8)<=k<=b
                    if k<b:
                        ages.append(b-k)
                        gaps=.5*np.abs(chances[k][1-j]-chances[b][1-j]).sum(axis=-1)
                        tv.append(float(gaps.mean()))
                    ct["episodes"]+=1
                    ct["history_slots"]+=r["history_slot"]
                    ct["active_coeffs_sum"]+=32
                    ct["parameters_sum"]+=r["parameters"]
                    ct["resident_sum"]+=r["resident"]
                    ct["archived_branches_sum"]+=r["archived"]
                    if r["branch"]:
                        op,rem,guard=r["branch"]
                        ct[op]+=1
                        ct["retira_"+rem]+=1
                        ct["proteger"]+=guard
                    batch=ticket(panel,i,"liga_"+str(j),(8*b+e)//2,e%2)
                    tapes.append((batch,r["tape"],r["reward"]))
            current=actual["states"]
            hist[b+1]=actual["views"]
            chances[b+1]=[behavior(v) for v in actual["views"]]
        assert len(ages)==(88 if arm.endswith("archivo") else 0)
        if arm.startswith("fija"):
            for first,last in zip(edu["states"],current,strict=True):
                assert first["router"]==last["router"]
                for f,l in zip(first["body"],last["body"],strict=True):
                    for prop in ("routes","serial","cold","touched"):
                        assert f[prop]==l[prop]
        output[arm]=dict(counts=dict(ct),prior_exposures=len(ages),mean_age=float(np.mean(ages)) if ages else 0.,
                         tv=float(np.mean(tv)) if tv else 0.)
    independent_tapes(tapes)
    return output,len(tapes)


def replay_judge(panel,i,pairs):
    if panel=="referencias": return 0
    home=unit(panel,i)
    verify(home/"juicio_sello.json")
    raw=load_json(home/"juicio.json")
    cells=descriptions(panel,i)
    factory=None
    if panel in PANELS:
        from reservados72 import Reserved
        factory=Reserved
    count=0
    for terrain in ("normal","barreras"):
        bouts=cells(terrain)
        rec=raw["tables"][terrain]
        assert [v["key"] for v in rec]==[x[0] for x in bouts]
        # Reverse the fixture order to exercise the batch layout and opponent separation.
        expected=evaluate([(l,r) for _,l,r in reversed(bouts)],tickets(panel,i,"examen_"+terrain,pairs),terrain,factory)
        assert list(reversed(expected))==[v["margins"] for v in rec]
        count+=sum(len(v) for v in expected)
    return count


def replay_transfer(panel,i,pairs):
    from reservados72 import Reserved
    home=unit(panel,i)
    verify(home/"extension_sello.json")
    output=load_json(home/"extension.json")
    tapes=[]
    probes=0
    for arm in ARMS:
        row=output["transfer"][arm]
        fam=target_family(panel,i)
        assert row["family"]==fam
        opps=row["opponents"]
        old=[warm_rival(i,j,15) for j in (0,1)]
        modes=[Life.restore(s) for s in checkpoint(panel,i,arm,12)["states"]]
        tests=tickets(panel,i,"juez_readaptacion",pairs)
        def check(names,goal):
            m=probe_agents(modes,names,tests,Reserved)
            assert m==goal
            return sum(map(len,m))
        probes+=check(old,row["A_initial"])+check(opps,row["B"]["0"])
        for label,opponents,limit in (("B",opps,32),("A",old,16)):
            for t in range(limit):
                path=home/"readaptacion"/arm/f"{label}_{4*(t//4+1):02d}.json"
                if t%4==0:
                    block=load_json(path)
                    assert digest([m.snapshot() for m in modes])==block["before"]
                visit=[ticket(panel,i,"practica_"+label+str(j),t//2,t%2) for j in (0,1)]
                records,_,_=train_episode(modes,opponents,visit,arm.startswith("din"),Reserved)
                assert records==block["games"][t%4]
                tapes.extend([(v,r["tape"],r["reward"]) for v,r in zip(visit,records,strict=True)])
                if t%4==3:
                    assert [m.snapshot() for m in modes]==block["states"]
                cut=t+1
                if label=="B" and cut in (4,16,32):
                    probes+=check(opps,row["B"][str(cut)])
                if label=="B" and cut==32:
                    probes+=check(old,row["A_return"]["0"])
                if label=="A" and cut in (4,8,16):
                    probes+=check(old,row["A_return"][str(cut)])
    independent_tapes(tapes)
    operations=0
    for arm in ("din_reciente","din_archivo"):
        v=intervention(panel,i,arm,pairs)
        assert v==output["intervention"][arm]
        operations+=sum(np.asarray(scores).size for scores in v["scores"].values())
    return len(tapes),probes,operations


def one(job):
    panel,i,pairs=job
    home=unit(panel,i)
    end=home/"auditoria_sello.json"
    with worker_lock(home/"auditoria.lock"):
        if end.exists():
            verify(end)
            return
        start=perf_counter()
        choices,trains=replay_core(panel,i)
        tests=replay_judge(panel,i,pairs)
        tr,ex,op=replay_transfer(panel,i,pairs) if panel in PANELS else (0,0,0)
        physical=home/"coste.json"
        save_json(home/"auditoria.json",dict(panel=panel,league=i,core_practice=trains,official_exams=tests,
            transfer_practice=tr,transfer_exams=ex,transaction_exams=op,arms=choices,seconds=perf_counter()-start,
            training_process_peak_mib=load_json(physical)["process_peak_mib"]))
        parents=[home/"entrenamiento_sello.json"]
        if tests: parents.append(home/"juicio_sello.json")
        if tr: parents.append(home/"extension_sello.json")
        seal(end,[home/"auditoria.json",*parents])


def audit(workers):
    end=OUT/"auditoria_sello.json"
    if end.exists():
        verify(end)
        return load_json(OUT/"auditoria.json")
    verify(OUT/"extensiones_sello.json")
    sz=load_json(OUT/"registro.json")["precision"]["choice"]
    joblist=[(p,i,k) for p,n,k in (("referencias",2,0),("piloto",4,32),("precision",12,32),*((x,sz["n"],sz["pairs"]) for x in PANELS)) for i in range(n)]
    from risk53 import policy
    policy()
    clock=perf_counter()
    parallel(one,joblist,workers)
    groups={}
    for panel in ("referencias","piloto","precision",*PANELS):
        rows=[load_json(unit(p,i)/"auditoria.json") for p,i,_ in joblist if p==panel]
        parts={name:sum(r[name] for r in rows) for name in ("core_practice","official_exams","transfer_practice","transfer_exams","transaction_exams")}
        diagnostics={}
        for arm in rows[0]["arms"]:
            source=[r["arms"][arm] for r in rows]
            counts=Counter()
            for s in source: counts.update(s["counts"])
            diagnostics[arm]=dict(counts=dict(counts),prior_exposures=sum(s["prior_exposures"] for s in source),
                                  tv=float(np.mean([s["tv"] for s in source])),mean_age=float(np.mean([s["mean_age"] for s in source])))
        groups[panel]=dict(counts=parts,arms=diagnostics,peak_worker_mib=max(r["training_process_peak_mib"] for r in rows))
    save_json(OUT/"auditoria.json",dict(groups=groups,seconds=perf_counter()-clock,workers=workers,
              games=sum(sum(g["counts"].values()) for g in groups.values())))
    seal(end,[OUT/"auditoria.json",OUT/"extensiones_sello.json",*(unit(p,i)/"auditoria_sello.json" for p,i,_ in joblist)])
    return load_json(OUT/"auditoria.json")
