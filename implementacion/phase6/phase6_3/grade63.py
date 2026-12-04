"""Retrospective balanced exams. No performance is returned to a learner or a mentor."""
import numpy as np
from base63 import unit,npz
from experiment import sha
from grade61 import balanced_scores
from life53 import rules
from neurodev_galaxy2.durability import load_json,save_json
from sensors53 import ARITY,NATIVE
from sensors63 import bank

def score(job):
    panel,life=job
    out=unit("scores",panel,life)
    if out.exists():
        assert load_json(out)["sha"]==sha(out.with_suffix(".npz"));return
    current=unit("teaching",panel,life);future=unit("autonomy",panel,life)
    t,h=load_json(current),load_json(future)
    assert t["sha"]==sha(current.with_suffix(".npz")) and h["sha"]==sha(future.with_suffix(".npz"))
    with np.load(current.with_suffix(".npz"),allow_pickle=False) as f: curves=f["curve"]
    with np.load(future.with_suffix(".npz"),allow_pickle=False) as f:
        world,novel,after,scratch,maps=(f[key] for key in ("world","novel","after","scratch","maps"))
    native=[];tables=[]
    old=rules(panel,630000+life)[0]
    for k,task in enumerate(t["tasks"]):
        x,_,y,ids=bank(panel,life,k,"alumno","judge")
        for role in ("experience","lesson"): assert not np.intersect1d(ids,bank(panel,life,k,"alumno",role)[3]).size
        native.append((x,y))
        tables.append((x,old[task][y],ARITY[k]))
    wscore=np.stack([balanced_scores(world[...,k,:,:],*tables[k]) for k in range(4)],axis=-1)
    post=np.stack([balanced_scores(after[...,k,:,:],*tables[k]) for k in range(4)],axis=-1)
    cv,dscore,fresh=[],[],[]
    for j,c in enumerate(t["cases"]):
        k=c["k"]
        assert (k,c["cap"],c["status"])==(h["cases"][j]["k"],h["cases"][j]["cap"],h["cases"][j]["status"])
        cv.append(balanced_scores(curves[j],*tables[k]))
        x,y=native[k]
        novel_exams=[(x,mp[:len(NATIVE[k])][y],ARITY[k]) for mp in maps[k]]
        dscore.append(np.stack([balanced_scores(novel[j,:,u],*e) for u,e in enumerate(novel_exams)],axis=1))
        fresh.append(np.stack([balanced_scores(scratch[j,u],*e) for u,e in enumerate(novel_exams)]))
        np.testing.assert_allclose(cv[-1][:,-1],wscore[j,:,0,k],rtol=0,atol=1e-12)
    npz(out.with_suffix(".npz"),curve=np.stack(cv),world=wscore,novel=np.stack(dscore),scratch=np.stack(fresh),after=post)
    save_json(out,dict(panel=panel,life=life,cases=len(cv),autonomy_sha=h["sha"],training_sha=t["sha"],sha=sha(out.with_suffix(".npz"))))
