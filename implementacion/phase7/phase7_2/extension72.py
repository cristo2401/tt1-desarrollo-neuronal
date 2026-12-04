"""Post-league adaptation and a single matched structural intervention, on disposable full-state clones."""
from time import perf_counter
import numpy as np
from learner71 import Life
from base72 import OUT,ARMS,FAMILIES,BLOCKS,unit,seed,digest,load_json,save_json,seal,verify,worker_lock
from arena72 import freeze,tickets,ticket,play
from league72 import train_episode,checkpoint,warm_rival
from judge72 import evaluate,reference_bank


def target_family(panel,i):
    order=np.random.default_rng(seed("familia de adaptación",panel,i//4)).permutation(4)
    return FAMILIES[order[i%4]]


def probe_agents(models,opps,batch,factory):
    before=[digest(m.snapshot()) for m in models]
    out=evaluate([(freeze(m),o) for m,o in zip(models,opps,strict=True)],batch,"normal",factory)
    assert before==[digest(m.snapshot()) for m in models]
    return out


def readapt(home,panel,i,arm,pairs):
    from reservados72 import Reserved
    orig=checkpoint(panel,i,arm,BLOCKS)["states"]
    models=[Life.restore(s) for s in orig]
    frozen=[Life.restore(s) for s in orig]
    fam=target_family(panel,i)
    off=0 if panel=="principal" else 2
    current=[f"{fam}/{off+(i+j)%2}" for j in (0,1)]
    familiar=[warm_rival(i,j,15) for j in (0,1)]
    tests=tickets(panel,i,"juez_readaptacion",pairs)
    def probe(opps):
        return probe_agents(models,opps,tests,Reserved)
    earlier=probe(familiar)
    arrival=probe(current)
    gains={"0":arrival}
    recovery={}
    for leg,opps,end in (("B",current,32),("A",familiar,16)):
        for start in range(0,end,4):
            path=home/"readaptacion"/arm/f"{leg}_{start+4:02d}.json"
            before=digest([m.snapshot() for m in models])
            if path.exists():
                block=load_json(path)
                if block["before"]!=before:
                    raise ValueError("bifurcación ajena")
                models=[Life.restore(s) for s in block["states"]]
            else:
                games=[]
                for e in range(start,start+4):
                    batch=[ticket(panel,i,"practica_"+leg+str(j),e//2,e%2) for j in (0,1)]
                    rows,_,_=train_episode(models,opps,batch,arm.startswith("din"),Reserved)
                    games.append(rows)
                save_json(path,dict(before=before,states=[m.snapshot() for m in models],games=games))
            t=start+4
            if leg=="B" and t in (4,16,32):
                gains[str(t)]=probe(current)
            if leg=="B" and t==32:
                recovery["0"]=probe(familiar)
            if leg=="A" and t in (4,8,16):
                recovery[str(t)]=probe(familiar)
    assert probe_agents(frozen,current,tests,Reserved)==arrival and [digest(m.snapshot()) for m in frozen]==[digest(s) for s in orig]
    return dict(family=fam,opponents=current,A_initial=earlier,B=gains,A_return=recovery)


def intervention(panel,i,arm,pairs):
    b=8
    previous=checkpoint(panel,i,arm,b)
    actual=checkpoint(panel,i,arm,b+1)
    states=[Life.restore(s) for s in previous["states"]]
    allviews={k:checkpoint(panel,i,arm,k)["views"] for k in set(r["checkpoint"] for g in actual["games"] for r in g)}
    common=[("recolector","recolector"),("alternante","alternante"),("externa",reference_bank()["externa_0_06"])]
    tests=tickets(panel,i,"juez_transaccion",pairs)
    audit=[]
    tables={}
    def evaluate_now(other):
        results=evaluate([(freeze(m),o) for group in (states,other) for m in group for _,o in common],tests,"normal")
        return np.array(results,dtype=int).reshape(2,2,len(common),len(tests)).tolist()
    for k,row in enumerate(actual["games"]):
        opp=[allviews[row[j]["checkpoint"]][1-j] for j in (0,1)]
        batch=[ticket(panel,i,"liga_"+str(j),(b*8+k)//2,k%2) for j in (0,1)]
        if k<3:
            records,_,_=train_episode(states,opp,batch,True)
            assert [r["tape"] for r in records]==[r["tape"] for r in row]
        elif k==3:
            other=[Life.restore(s.snapshot()) for s in states]
            _,tapes,traces=play([freeze(m) for m in states],opp,batch,record=True)
            for j in (0,1):
                assert tapes[j].tobytes().hex()==row[j]["tape"]
                old=states[j].update(traces[j])["decision"]
                other[j].update(traces[j],structure=False)
                action=[old["op"],old["removal"],old["protect"]]
                assert action==row[j]["branch"]
                audit.append(dict(action=action,recent_return=sum(actual["games"][q][j]["reward"] for q in range(4))))
            tables["0"]=evaluate_now(other)
        else:
            for group in (states,other):
                train_episode(group,opp,batch,False)
    tables["4"]=evaluate_now(other)
    return dict(agents=audit,judges=[k for k,_ in common],scores=tables)


def extra(job):
    panel,i,pairs=job
    home=unit(panel,i)
    end=home/"extension_sello.json"
    with worker_lock(home/"extension.lock"):
        if end.exists():
            verify(end)
            return
        verify(OUT/"examenes_sello.json")
        start=perf_counter()
        transfer={arm:readapt(home,panel,i,arm,pairs) for arm in ARMS}
        event={arm:intervention(panel,i,arm,pairs) for arm in ("din_reciente","din_archivo")}
        path=home/"extension.json"
        save_json(path,dict(transfer=transfer,intervention=event,seconds=perf_counter()-start))
        seal(end,[path,home/"juicio_sello.json",*sorted((home/"readaptacion").glob("*/*.json"))])
