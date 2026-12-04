"""Eight-byte local dictionaries, against budget-matched conventional formats in new lives."""
from functools import lru_cache
import subprocess
import sys
import time

import numpy as np
from sklearn.cluster import KMeans

from base61 import OUT, ROOT, PANELS, rng, unit, npz
from anatomy53 import CODES
from campaign_r8 import seal
from cohort61 import cases, fidelity_inputs, problem_id, recovery_bank, repair_stream
from common53 import check
from engram61 import Writer, encode, decode
from experiment import sha
from grade61 import balanced_scores
from lesions import read_student, excise
from life53 import Learner, rules
from neurodev_galaxy2.durability import load_json, save_json
from readers61 import bank
from recover61 import implant, run_steps
from refine_data61 import R, JOBS
from run60 import parallel
from sensors53 import ARITY, DOMAINS, banks as old_banks
from stats61 import hit, interval, life_means, boot
from workflow61 import pairs

METHODS = ("replay","dictionary","direct","fixed1","fixed2","scalar","basis","product")
LEARN = ("scalar","basis","product")
BASE = ("direct","fixed1","fixed2")


def train_tables():
    start = time.perf_counter()
    records = []
    for p in PANELS:
        for i in range(12):
            for _,row,original,_ in cases(p,i,True):
                m = read_student(original)
                records.append(np.stack([h.weights(row["branch"]) for h in m.body.heads]))
    w = np.asarray(records)
    def table(x, size):
        model = KMeans(size, n_init=10, random_state=6211, max_iter=300)
        return model.fit(x).cluster_centers_.astype("<f4")
    scalar = np.sort(table(w.reshape(-1,1),16).ravel())
    basis = np.stack([np.sort(table(w[:,:,k].reshape(-1,1),16).ravel()) for k in range(8)])
    product = table(w.swapaxes(1,2).reshape(-1,2),256)
    npz(R/"tables.npz",scalar=scalar,basis=basis,product=product)
    save_json(R/"fit.json",{"records":len(w),"seconds":time.perf_counter()-start,
                            "bytes":{k:a.nbytes for k,a in (("scalar",scalar),("basis",basis),("product",product))}})


@lru_cache(maxsize=1)
def tables():
    with np.load(R/"tables.npz") as f:
        return {k:f[k] for k in f.files}


def levels(method):
    if method.startswith("fixed"):
        spread = float(method[-1])
        return np.linspace(-spread,spread,16)[None,:]
    if method == "scalar":
        return tables()["scalar"][None,:]
    return tables()["basis"]


def write_packet(writer, method):
    if method == "replay":
        return b""
    if method in ("dictionary","direct"):
        return encode(writer,method,8)[0]
    if method == "product":
        ids = np.square(writer.local.T[:,None,:] - tables()["product"][None]).sum(2).argmin(1)
        data = ids.astype("u1")
    else:
        ids = np.abs(writer.local[:,:,None] - levels(method)).argmin(2)
        data = (ids[0] | (ids[1]<<4)).astype("u1")
    return bytes((2,METHODS.index(method),writer.routes,0))+data.tobytes()


def read_packet(packet, pupil):
    if packet[0] == 1:
        return decode(packet,pupil)
    if len(packet) != 12 or packet[0] != 2:
        raise ValueError("Invalid eight-byte packet")
    method = METHODS[packet[1]]
    if method not in (*LEARN,"fixed1","fixed2"):
        raise ValueError("Unknown version-two format")
    ix = np.frombuffer(packet[4:], dtype="u1")
    if method == "product":
        w = tables()["product"][ix].T
    else:
        lookup = np.broadcast_to(levels(method),(8,16))
        w = np.stack((lookup[np.arange(8),ix&15],lookup[np.arange(8),ix>>4]))
    return w.astype(float),packet[2]


def file_for(stage,p,i,old,suffix=".json"):
    return R / (("cal_" if old else "") + stage) / f"{p}_{i:04}{suffix}"


def generate(job):
    panel,life,old = job
    dest = file_for("trajectories",panel,life,old)
    archive = dest.with_suffix(".npz")
    if dest.exists():
        assert sha(archive)==load_json(dest)["sha"]
        return
    public = old_banks(panel,life,"public") if old else bank(panel,life,"experience")
    current = recovery_bank(panel,life,old)
    fx = fidelity_inputs(public,panel,life,old)
    arr, meta = {}, []
    for key,row,orig,student in cases(panel,life,old):
        if row["moment"] != "return":
            continue
        t, tag = row["task"],row["tag"]
        m = read_student(orig)
        writer = Writer.before_lesion(m,row["branch"],tag,t//2)
        packets = [write_packet(writer,name) for name in METHODS]
        prev = np.array([m.readout(v) for v in row["tags"]])
        excise(m,row["branch"])
        assert m.snapshot()==student
        n = len(METHODS)
        shared, local = np.empty((n,2,8)),np.empty((n,2,8))
        rest, serves = np.zeros((n,8,2,8)),np.zeros((n,8),bool)
        for j,packet in enumerate(packets):
            body = Learner.restore(student)
            w, mask = read_packet(packet,body) if packet else (np.zeros((2,8)),1<<tag)
            implant(body,w,tag,mask)
            for bit,h in enumerate(body.body.heads):
                source = h.routes[tag]
                shared[j,bit],local[j,bit] = h.common,h.live[source]
                for q,ref in h.routes.items():
                    if ref == source:
                        serves[j,q] = True
                    elif ref is not None:
                        rest[j,q,bit] = h.weights(ref)
        x, y, _, ids = repair_stream(panel,life,old,t,"return",current,public)
        rx,ry,rt = map(np.asarray,zip(*m.rows,strict=True))
        draws = rng("replay",panel,problem_id(life,old),t,"return").integers(len(rx),size=(12,8))
        curve, world = run_steps((shared,local,rest,serves,np.tile(row["tags"],(n,1))),rx,ry,rt,draws,x,CODES[ARITY[t//2]][y],None)
        rmse = np.sqrt(np.square((curve[:,0]-prev[t])@fx[t//2].T).mean((1,2)))
        payloads = np.stack([np.frombuffer(p.ljust(12,b"\0"),dtype="u1") for p in packets])
        for field,value in dict(curve=curve,world=world[:,-1],before=prev,rmse=rmse,packets=payloads,ids=ids).items():
            arr.setdefault(field,[]).append(value)
        meta.append({"case":key,"task":t})
    npz(archive,**{k:np.stack(v) for k,v in arr.items()})
    save_json(dest,{"cases":meta,"sha":sha(archive)})


def score(job):
    panel,life,old = job
    source = file_for("trajectories",panel,life,old)
    dest = file_for("scores",panel,life,old)
    if dest.exists():
        assert load_json(dest)["sha"] == sha(dest.with_suffix(".npz"))
        return
    meta = load_json(source)
    jbank = recovery_bank(panel,life,old,True)
    mapping = rules(panel,problem_id(life,old))[0]
    judges = [(jbank[t//2][0],mapping[t][jbank[t//2][2]],ARITY[t//2]) for t in range(8)]
    costs, hits, oldtasks, curves = [],[],[],[]
    with np.load(source.with_suffix(".npz")) as raw:
        if meta["cases"]:
            all_curve, world, before, allids = (raw[k] for k in ("curve","world","before","ids"))
        for i,row in enumerate(meta["cases"]):
            t = row["task"]
            assert not set(allids[i]) & set(jbank[t//2][3])
            acc = balanced_scores(all_curve[i],*judges[t])
            prior = np.array([balanced_scores(w,*j) for w,j in zip(before[i],judges,strict=True)])
            after = np.stack([balanced_scores(world[i,:,s],*j) for s,j in enumerate(judges)],axis=1)
            c,h = hit(acc,prior[t]-.02)
            costs.append(c)
            hits.append(h)
            oldtasks.append(np.delete(after-prior,t,axis=1).mean(1))
            curves.append(acc)
    path = dest.with_suffix(".npz")
    npz(path,cost=costs,hit=hits,old=oldtasks,curve=curves)
    save_json(dest,{"sha":sha(path),"source_sha":meta["sha"]})


def gather_results(jobs,old):
    fields = {}
    total = 0
    for p,i in jobs:
        with np.load(file_for("scores",p,i,old,".npz")) as f, np.load(file_for("trajectories",p,i,old,".npz")) as tr:
            if len(f["cost"]):
                for key in ("cost","old","curve","hit","rmse"):
                    fields.setdefault(key,[]).append((tr[key] if key=="rmse" else f[key]).mean(0))
                total += len(f["cost"])
    return {k:np.stack(v) for k,v in fields.items()},total


def stages(old):
    jobs = pairs(0,True) if old else JOBS
    prefix = "cal_" if old else ""
    design = R/"design.json"
    seal(design,[ROOT/"REFINAMIENTO.md",ROOT/"refine61.py",ROOT/"refine_data61.py",R/"reader_design.json",
                 OUT/"analysis_seal.json",OUT/"resources_seal.json"])
    fitted = R/"table_seal.json"
    if not fitted.exists():
        train_tables()
        seal(fitted,[design,R/"tables.npz",R/"fit.json"])
    check(fitted)
    tr = R/f"{prefix}trajectories_seal.json"
    if not tr.exists():
        parents = [fitted]
        if not old:
            parents += [R/"choice_seal.json",R/"cohorts.json"]
            for parent in parents: check(parent)
        parallel(generate,[(p,i,old) for p,i in jobs],10)
        seal(tr,[*parents,*(file_for("trajectories",p,i,old,s) for p,i in jobs for s in (".json",".npz"))])
    check(tr)
    scored = R/f"{prefix}score_seal.json"
    if not scored.exists():
        parents = [tr]
        if not old:
            subprocess.run([sys.executable,"-B",str(ROOT/"refine_data61.py"),"--private"],check=True)
            parents += [R/"judge_readers.json"]
        parallel(score,[(p,i,old) for p,i in jobs],10)
        seal(scored,[*parents,*(file_for("scores",p,i,old,s) for p,i in jobs for s in (".json",".npz"))])
    check(scored)


def run():
    subprocess.run([sys.executable,"-B",str(ROOT/"refine_data61.py")],check=True)
    stages(True)
    choice = R/"choice.json"
    if not choice.exists():
        cal,total = gather_results(pairs(0,True),True)
        def rank(name):
            j = METHODS.index(name)
            return cal["cost"][:,j].mean(),cal["rmse"][:,j].mean(),name
        save_json(choice,{"selected":min(LEARN,key=rank),"conventional":min(BASE,key=rank),"cases":total,
                          "costs":dict(zip(METHODS,cal["cost"].mean(0).tolist(),strict=True))})
    seal(R/"choice_seal.json",[choice,R/"cal_score_seal.json",R/"design.json"])
    stages(False)
    end = R/"summary_seal.json"
    if end.exists():
        check(end)
        return
    chosen = load_json(choice)
    selected = METHODS.index(chosen["selected"])
    conventional = METHODS.index(chosen["conventional"])
    panels = {}
    for p in PANELS:
        data,total = gather_results([(p,i) for pp,i in JOBS if pp==p],False)
        draws = boot(len(data["cost"]),p,"refinement")
        contrasts = {}
        for key,j in (("old_dictionary",1),("conventional",conventional),("replay",0),("original_direct",2)):
            contrasts[key] = {"saved":interval(data["cost"][:,j]-data["cost"][:,selected],draws),
                              "collateral":interval(data["old"][:,selected]-data["old"][:,j],draws)}
        panels[p] = {"cases":total,"lives":len(data["cost"]),"contrasts":contrasts,
                     "arms":{a:{"cost":interval(data["cost"][:,j],draws),"curve":data["curve"][:,j].mean(0).tolist(),
                                "recovered":float(data["hit"][:,j].mean()),"rmse":float(data["rmse"][:,j].mean())}
                             for j,a in enumerate(METHODS)}}
    improved = all(q["contrasts"]["old_dictionary"]["saved"]["ci"][0]>0 for q in panels.values())
    def wins(q):
        c = q["contrasts"]["conventional"]
        return c["saved"]["mean"]>=1 and c["saved"]["ci"][0]>0 and c["collateral"]["ci"][0]>-.02
    equivalent = all(q["contrasts"]["conventional"]["saved"]["ci"][0]>-4 and
                     q["contrasts"]["conventional"]["collateral"]["ci"][0]>-.02 for q in panels.values())
    save_json(R/"summary.json",{"panels":panels,"choice":chosen,"improved_over_old":improved,
              "superior_to_conventional":bool(improved and all(wins(q) for q in panels.values())),
              "noninferior_four_examples":equivalent,"resources":load_json(R/"fit.json")})
    seal(end,[R/"summary.json",R/"score_seal.json",R/"choice_seal.json"])
    print("Refinamiento evaluado con dos nuevos paneles.",flush=True)


if __name__=="__main__":
    from neurodev_galaxy2.durability import worker_lock
    with worker_lock(R/".campaign.lock"):
        run()
