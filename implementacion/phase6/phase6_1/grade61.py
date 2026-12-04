"""Post-hoc scoring of precommitted trajectories. This stage cannot change a student's trajectory."""
import numpy as np

from base61 import OUT, ROOT, unit, npz
from cohort61 import novel_rule, problem_id, recovery_bank
from common53 import check
from experiment import sha
from life53 import rules
from neurodev_galaxy2.durability import load_json, save_json
from readers61 import bank as new_bank
from sensors53 import ARITY, banks as old_banks


def balanced_scores(weights, x, y, arity):
    dims = weights.shape[:-2]
    unique, inv = np.unique(weights.reshape(-1,16), axis=0, return_inverse=True)
    counts = np.bincount(y,minlength=arity)
    if not np.all(counts):
        raise ValueError("Judge has an empty class")
    importance = 1/(arity*counts[y])
    out = []
    for w in np.array_split(unique, max(1,(len(unique)+127)//128)):
        z = (w.reshape(-1,8)@x.T).reshape(-1,2,len(x))+x[:,1]
        a,b = z[:,0],z[:,1]
        if arity == 2:
            pred = (a+b > 0).astype("i1")
        elif arity == 3:
            pred = np.where(np.maximum(a,b) <= 0, 0, np.where(a >= b, 1, 2))
        elif arity == 4:
            pred = (a > 0).astype("i1") + 2*(b > 0)
        else:
            raise ValueError("Unsupported arity")
        out.extend((pred == y) @ importance)
    return np.asarray(out)[inv.reshape(-1)].reshape(dims)


def grade_life(job):
    panel, life, historical = job
    trajectory_group = "cal_trajectories" if historical else "trajectories"
    score_group = "cal_scores" if historical else "scores"
    dest = unit(score_group,panel,life)
    tensor = dest.with_suffix(".npz")
    if dest.exists():
        if load_json(dest)["array_sha"] != sha(tensor):
            raise ValueError("Modified grades")
        return
    source = unit(trajectory_group,panel,life)
    meta = load_json(source)
    assert meta["array_sha"] == sha(source.with_suffix(".npz"))
    key = problem_id(life,historical)
    mapping = rules(panel,key)[0]
    judges = recovery_bank(panel,life,historical,True)
    exp = old_banks(panel,life,"public") if historical else new_bank(panel,life,"experience")
    current = recovery_bank(panel,life,historical)
    for k, (_,_,_,ids) in enumerate(judges):
        assert not set(ids) & (set(exp[k][3]) | set(current[k][3]))
    tables = [(judges[t//2][0],mapping[t][judges[t//2][2]],ARITY[t//2]) for t in range(8)]
    novel = [novel_rule(mapping,panel,key,t)[judges[t//2][2]] for t in range(8)]
    scores = {}
    def append(k,v):
        scores.setdefault(k,[]).append(v)
    with np.load(source.with_suffix(".npz"), allow_pickle=False) as data:
        # Decompress each stored tensor once per life.
        arrays = {key:data[key] for key in ("before","lesion","curve","world","novel","example_ids")} if meta["cases"] else {}
        for i,row in enumerate(meta["cases"]):
            t = row["task"]
            x, y, arity = tables[t]
            assert not set(arrays["example_ids"][i]) & set(judges[t//2][3])
            append("a",balanced_scores(arrays["curve"][i],x,y,arity))
            append("d",balanced_scores(arrays["novel"][i],x,novel[t],arity))
            append("world",np.stack([balanced_scores(arrays["world"][i,:,:,u],*e) for u,e in enumerate(tables)],axis=-1))
            for which in ("before","lesion"):
                append(which,np.array([balanced_scores(arrays[which][i,u],*e) for u,e in enumerate(tables)]))
    npz(tensor, **{k:np.stack(v) for k,v in scores.items()})
    save_json(dest, {"panel":panel,"life":life,"n_cases":len(meta["cases"]),"array_sha":sha(tensor),
                     "trajectory_sha":meta["array_sha"]})


def grade(historical):
    from campaign_r8 import seal
    from run60 import parallel
    from workflow61 import pairs
    name = "cal_scores" if historical else "scores"
    tr = "cal_trajectories" if historical else "trajectories"
    parent = OUT / f"{tr}_seal.json"
    check(parent)
    required = [parent,ROOT/"grade61.py",ROOT/"stats61.py",ROOT/"CONTRASTES.md",ROOT/"PROTOCOL.md"]
    if historical:
        jobs = pairs(0,True)
    else:
        n = load_json(OUT/"choice.json")["n"]
        required += [OUT/"choice_seal.json",OUT/"sensors"/f"judges_{n}.json"]
        check(required[-1])
        jobs = pairs(n)
    design = OUT / f"{name}_design.json"
    seal(design,required)
    end = OUT / f"{name}_seal.json"
    if not end.exists():
        parallel(grade_life, [(p,i,historical) for p,i in jobs],10)
        seal(end,[design,*(unit(name,p,i,s) for p,i in jobs for s in (".npz",".json"))])
    check(end)
    print("Puntuación completa:", name, len(jobs), "vidas",flush=True)
