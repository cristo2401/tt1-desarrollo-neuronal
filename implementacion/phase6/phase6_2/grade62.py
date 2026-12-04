"""Read-only, retrospective exams using student readouts only."""
import numpy as np
from base62 import unit, npz
from ecology62 import rules
from experiment import sha
from grade61 import balanced_scores
from neurodev_galaxy2.durability import load_json, save_json
from sensors53 import ARITY
from sensors62 import bank

def grade(job):
    panel,life=job
    dest=unit("scores",panel,life)
    if dest.exists():
        if sha(dest.with_suffix(".npz"))!=load_json(dest)["array_sha"]: raise ValueError("Changed scores")
        return
    source=unit("traces",panel,life)
    record=load_json(source)
    assert record["array_sha"]==sha(source.with_suffix(".npz"))
    maps=rules(panel,620000+life)[0]
    tables=[]
    for k,t in enumerate(record["tasks"]):
        x,_,native,ids=bank(panel,life,"alumno",k,"judge")
        for role in ("experience","lesson"):
            other=bank(panel,life,"alumno",k,role)[3]
            assert not np.intersect1d(ids,other).size
        tables.append((x,maps[t][native],ARITY[k]))
    with np.load(source.with_suffix(".npz"),allow_pickle=False) as data:
        raw,weights=data["curve"],data["world"]
    curve=np.stack([balanced_scores(raw[i],*tables[c["k"]]) for i,c in enumerate(record["cases"])])
    world=np.stack([balanced_scores(weights[:,:,:,k],*tables[k]) for k in range(4)],axis=-1)
    ix=np.arange(len(curve))
    k=np.array([r["k"] for r in record["cases"]])
    for t,j in ((0,0),(12,1)):
        np.testing.assert_allclose(curve[:,:,t],world[ix,:,j,k],rtol=0,atol=1e-12)
    npz(dest.with_suffix(".npz"),curve=curve,world=world)
    save_json(dest,dict(panel=panel,life=life,n=len(curve),array_sha=sha(dest.with_suffix(".npz")),
                       trajectory_sha=record["array_sha"]))
