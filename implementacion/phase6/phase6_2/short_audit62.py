"""Independently recalculate the 32-example intervention on native organisms and exam predictions."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import numpy as np
from base62 import OUT, ROOT, rng
from campaign_r8 import seal
from common53 import check
from ecology62 import World
from anatomy53 import CODES
from lesions import read_student
from life53 import Visit, balanced, rules
from neurodev_galaxy2.durability import load_json,save_json
from risk53 import policy
from sensors53 import ARITY, DOMAINS, dataset
from sensors62 import FAMILIES, bank, partition
from short_sensors62 import N, P, R
from short62 import ARMS, JOBS, path

def replay(job):
    panel,life=job
    counts=Counter()
    rec=load_json(path("traces",panel,life))
    world=World(panel,life)
    temp=load_json(OUT/"choice.json")["temperature"]
    with np.load(path("traces",panel,life,".npz"),allow_pickle=False) as f:
        checkpoints=json.loads(f["checkpoints"].tobytes())
        order,pools,curves=f["order"],f["pool"],f["curve"]
    with np.load(path("scores",panel,life,".npz"),allow_pickle=False) as f: scored=f["world"]
    judges=[]
    for k,t in enumerate(rec["tasks"]):
        x,_,y,_=bank(panel,life,"alumno",k,"judge")
        judges.append((x,rules(panel,620000+life)[0][t][y]))
    for i,c in enumerate(rec["cases"]):
        k=c["k"];d=world.data["alumno",k];state=checkpoints["cases"][i]
        asn=c["assignment"];mentor=asn["random"];counts["cases"]+=1
        random=rng("lesson",panel,life,k,c["capacity"],c["status"])
        groups=random.permutation(len(d.ly))[:48].reshape(2,24)
        draws=random.random((12,8))[:2]
        reservoir=random.random(192)[:32]
        assert np.array_equal(d.lids[groups],pools[i]) and len(np.unique(pools[i]))==48
        assert np.array_equal(order[i,0],order[i,1]) and np.array_equal(order[i,2],order[i,3]) and np.array_equal(order[i,2],order[i,4])
        if mentor is not None:
            donor=read_student(checkpoints["mentors"][k][mentor])
            family=FAMILIES[mentor//2]
            source=world.data[family,k]
            donor_tag=donor.router.resolve(k,source.signature,False)
            counts["teacher_present"]+=1
        for a in range(len(ARMS)):
            m=read_student(state["initial"])
            tag=m.router.resolve(k,d.signature,False)
            code=CODES[ARITY[k]]
            selected=np.take_along_axis(groups,order[i,a],axis=1)
            assert len(np.unique(selected))==32
            for step,ix in enumerate(selected):
                x=d.lx[ix];y=d.ly[ix]
                hard=code[y]
                target=hard
                if a in (1,3,4) and mentor is not None:
                    sx=source.lx[ix]
                    z=np.column_stack([head.predict(donor_tag,sx) for head in donor.body.heads])@code.T
                    p=np.exp((z-z.max(1,keepdims=True))/temp)
                    p=p/p.sum(1,keepdims=True)
                    if a==4: p=np.concatenate([p[:,-1:],p[:,:-1]],axis=1)
                    target=.65*hard+.35*(p@code)
                if m.rows:
                    memory=[m.rows[int(u*len(m.rows))] for u in draws[step]]
                    rx,ry,rt=map(np.asarray,zip(*memory,strict=True))
                else: rx,ry,rt=x[:8],hard[:8],np.full(8,tag)
                m.body.update(tag,x,target,rx,ry,rt,np.eye(16))
                np.testing.assert_allclose(m.readout(tag),curves[i,a,step+1],atol=1e-12,rtol=1e-12)
                counts["native_updates"]+=1
            v=Visit(world.tasks[k],k,d.signature,None,None,d.lx[selected],code[d.ly[selected]],draws,reservoir,[])
            m.retain(v,tag)
            expected=state["immediate"][a]
            for name in ("router","replay","total"): assert m.snapshot()[name]==expected[name]
            for t,label in ((1,"immediate"),(5,"final")):
                fitted=read_student(state[label][a])
                for domain,(jx,jy) in enumerate(judges):
                    tag0=fitted.router.resolve(domain,world.data["alumno",domain].signature,False)
                    score=balanced(fitted.body.prediction(tag0,jx,ARITY[domain]),jy,ARITY[domain])
                    assert abs(score-scored[i,a,t,domain])<1e-10
                    counts["exam_scores"]+=1
            if a in (0,3) and k==life%4:
                fitted=read_student(expected)
                for s,domain in enumerate(c["interference"]):
                    assert domain!=k
                    fitted.encounter(world.visit("alumno",domain,"interference",k,s),10+s,"inferred",policy(),False)
                    counts["interference_visits"]+=1
                assert fitted.snapshot()==state["final"][a]
    return dict(counts)

def audit():
    check(R/"results_seal.json")
    dest=R/"audit_seal.json"
    if dest.exists(): check(dest);return
    counts={p:Counter() for p in P}
    for k in range(4):
        _,labels,orig=dataset(k)
        baseline=partition(k,labels,orig)
        original=np.concatenate(list(baseline.values()))
        new=[]
        for p in P:
            reference=bank(p,0,"alumno",k,"judge")[3]
            assert not np.intersect1d(original,reference).size
            new.append(reference)
            for i in range(N):
                ids=bank(p,i,"alumno",k,"judge")[3]
                assert np.array_equal(ids,reference)
        assert not np.intersect1d(*new).size
    with ProcessPoolExecutor(max_workers=12,mp_context=mp.get_context("fork")) as pool:
        for (p,i),result in zip(JOBS,pool.map(replay,JOBS),strict=True): counts[p].update(result)
    file=R/"audit.json"
    save_json(file,dict(counts={k:dict(v) for k,v in counts.items()},new_readers=8*len(JOBS),
                       disjoint_exams=True,student_presentations_per_arm=32))
    seal(dest,[file,ROOT/"short_audit62.py",R/"results_seal.json"])
    print("Auditoría R1 terminada.",flush=True)
