"""Exploratory, label-budget-matched teacher-free hard example selection in R1 twins."""
import json
import numpy as np
from base62 import OUT, ROOT, npz
from campaign_r8 import seal
from common53 import check
from ecology62 import World, probabilities, logits
from experiment import sha
from life53 import Learner, balanced, rules
from neurodev_galaxy2.durability import load_json, save_json, worker_lock
from run60 import parallel
from sensors53 import ARITY
from sensors62 import FAMILIES,bank
from short62 import JOBS, P, N, path
from short_sensors62 import R
from stats62 import summarize
from teach62 import Lesson, select_rows, withdraw

E=R/"control_curriculo"

def diff_path(p,i):
    return E/"lives"/f"{p}_{i:03}.npz"

def build(job):
    panel,life=job
    target=diff_path(panel,life)
    if target.exists():
        with np.load(target,allow_pickle=False) as f:
            assert {"weights","orders","checkpoints"}==set(f.files)
        return
    world=World(panel,life)
    meta=load_json(path("traces",panel,life))
    with np.load(path("traces",panel,life,".npz"),allow_pickle=False) as f:
        original=json.loads(f["checkpoints"].tobytes()); reference=f["order"]
    temp=load_json(OUT/"choice.json")["temperature"]
    weights,orders,states=[],[],[]
    for i,c in enumerate(meta["cases"]):
        k=c["k"];d=world.data["alumno",k];start=original["cases"][i]["initial"]
        lesson=Lesson(world,k,c["capacity"],c["status"],temp,None)
        lesson.pool=lesson.pool[:2];lesson.draw=lesson.draw[:2];lesson.retain=lesson.retain[:32]
        # A constant additive score gives exactly the ranking by 1 - p_student(y|x).
        # No trained donor or donor prediction is supplied to this branch.
        self_only=lesson.teach(start,{"lesson_logits":np.zeros((len(d.ly),ARITY[k]))},"adaptive","hard")
        for t,ix in enumerate(lesson.pool):
            px=probabilities(logits(self_only["curve"][t],d.lx[ix],k),temp)
            expected=select_rows(d.ly[ix],1-px[np.arange(24),d.ly[ix]])
            assert np.array_equal(expected,self_only["order"][t])
        j=c["assignment"]["random"]
        if j is None:
            schedule=reference[i,0]
        else:
            family=FAMILIES[j//2];source=world.data[family,k]
            donor=Learner.restore(original["mentors"][k][j])
            w=world.weight(donor,family,k)
            schedule=[]
            for ix in lesson.pool:
                probs=probabilities(logits(w,source.lx[ix],k),temp)
                schedule.append(select_rows(d.ly[ix],probs[np.arange(len(ix)),d.ly[ix]]))
        only_teacher=lesson.teach(start,None,"uniform","hard",schedule)
        case=[];case_states=[]
        for arm in (self_only,only_teacher):
            after,final,_=withdraw(arm["snap"],world,lesson.visits)
            case.append(after[[0,-1]])
            case_states.append([arm["snap"],final])
        weights.append(np.stack(case));states.append(case_states)
        orders.append(np.stack((self_only["order"],only_teacher["order"])))
    data=json.dumps(states,separators=(",",":"),allow_nan=False).encode()
    npz(target,weights=np.stack(weights),orders=np.stack(orders).astype("u1"),checkpoints=np.frombuffer(data,"u1"))

def examine(job):
    panel,life=job
    dst=diff_path(panel,life)
    world=World(panel,life)
    meta=load_json(path("traces",panel,life))
    with np.load(dst,allow_pickle=False) as f:
        s=json.loads(f["checkpoints"].tobytes());w=f["weights"];order=f["orders"]
    with np.load(path("scores",panel,life,".npz"),allow_pickle=False) as f: old_scores=f["world"]
    with np.load(path("traces",panel,life,".npz"),allow_pickle=False) as f: old_order=f["order"]
    tables=[]
    for k,t in enumerate(meta["tasks"]):
        x,_,y,_=bank(panel,life,"alumno",k,"judge")
        tables.append((x,rules(panel,620000+life)[0][t][y]))
    rows=[]
    for i,c in enumerate(meta["cases"]):
        k=c["k"];arr=np.zeros((2,2,4))
        for a in range(2):
            for t in range(2):
                m=Learner.restore(s[i][a][t])
                np.testing.assert_allclose(world.world_weights(m),w[i,a,t],rtol=0,atol=1e-13)
                for dom,(x,y) in enumerate(tables):
                    tag=m.router.resolve(dom,world.data["alumno",dom].signature,False)
                    arr[a,t,dom]=balanced(m.body.prediction(tag,x,ARITY[dom]),y,ARITY[dom])
        old=old_scores[i][:,[1,5],:]
        qualified=c["assignment"]["random"] is not None
        overlap=np.mean([len(set(xs)&set(ys))/len(xs) for xs,ys in zip(order[i,0],old_order[i,2],strict=True)])
        rows.append(dict(life=life,status=c["status"],qualified=qualified,overlap=overlap,k=k,
                         baseline=old[0],mentor=old[2],own=arr[0],teacher_only=arr[1]))
    return rows

def main(verify=False):
    end=E/"results_seal.json"
    if verify:
        for s in ("design","trajectories","results_seal"):check(E/(s+".json"))
        return
    with worker_lock(E/".lock"):
        if end.exists():check(end);return
        source=E/"design.json"
        seal(source,[R/"results_seal.json",R/"audit_seal.json",ROOT/"CONTROL_CURRICULO.md",ROOT/"curriculum62.py",
                     ROOT/"teach62.py",ROOT/"short62.py",ROOT/"stats62.py"])
        tr=E/"trajectories.json"
        if not tr.exists():
            parallel(build,JOBS,15)
            seal(tr,[source,*(diff_path(*job) for job in JOBS)])
        check(tr)
        from concurrent.futures import ProcessPoolExecutor
        import multiprocessing as mp
        grouped={p:[] for p in P}
        with ProcessPoolExecutor(max_workers=12,mp_context=mp.get_context("fork")) as pool:
            for (p,_),rows in zip(JOBS,pool.map(examine,JOBS),strict=True):grouped[p].extend(rows)
        results={}
        for p,rows in grouped.items():
            contrasts={"mentor_vs_autonomo_con_misma_elegibilidad":lambda c:c["mentor"]-(c["own"] if c["qualified"] else c["baseline"]),
                       "mentor_vs_autonomo_siempre":lambda c:c["mentor"]-c["own"],
                       "autonomo_siempre_vs_uniforme":lambda c:c["own"]-c["baseline"],
                       "mentor_vs_solo_confianza_docente":lambda c:c["mentor"]-c["teacher_only"]}
            out={}
            for label,fn in contrasts.items():
                out[label]={}
                for key in ("A","otras"):
                    def extract(c,t):
                        values=fn(c)[t]
                        return values[c["k"]] if key=="A" else np.delete(values,c["k"]).mean()
                    out[label][key]=[summarize(rows,lambda c,t=t:extract(c,t),True) for t in (0,1)]
            out["solapamiento_con_mentor"]=summarize([c for c in rows if c["qualified"]],lambda c:c["overlap"])
            results[p]=out
        output=E/"results.json"
        save_json(output,dict(panels=results,exam_native_scores=16*sum(map(len,grouped.values())),
                             families=len(JOBS),exploratory=True))
        seal(end,[tr,output,R/"scores.json",ROOT/"curriculum62.py"])
        print("Control autónomo verificado en",sum(map(len,grouped.values())),"situaciones.",flush=True)

if __name__=="__main__":
    import sys
    main("--verify" in sys.argv)
