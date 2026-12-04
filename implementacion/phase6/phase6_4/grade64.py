"""Grade frozen weights on examples unavailable to the controller and all writers."""
import numpy as np
from base64tt import addr,npz
from ecology64 import finished
from grade61 import balanced_scores
from life53 import rules
from experiment import sha
from neurodev_galaxy2.durability import load_json,save_json
from sensors53 import ARITY
from sensors64 import bank

def score(job):
    p,i=job
    if finished("scores",p,i):return
    src=addr("traces",p,i);dest=addr("scores",p,i)
    meta=load_json(src);assert meta["sha"]==sha(src.with_suffix(".npz"))
    maps=rules(p,640000+i)[0];birth="b5" in p
    regular=[];novel=[]
    for k,t in enumerate(meta["tasks"]):
        x,_,native,ids=bank(p,i,k,"alumno","judge")
        for role in ("experience","lesson"):
            assert not np.intersect1d(ids,bank(p,i,k,"alumno",role)[3]).size
        regular.append((x,maps[t][native],ARITY[k]))
        novel.append([(x,np.asarray(mp)[native],ARITY[k]) for mp in meta["maps"][k]])
    def all_domains(w):
        return np.stack([balanced_scores(w[...,k,:,:],*e) for k,e in enumerate(regular)],axis=-1)
    def grade_d(w,k):
        return np.stack([balanced_scores(w[:,q],*e) for q,e in enumerate(novel[k])],axis=1)
    with np.load(src.with_suffix(".npz"),allow_pickle=False) as f:
        if not meta["cases"]:results={}
        else:
            keys=("before","post","D","geneD","genePost") if birth else ("before","bare","curve","world","D","post","rD","rPost")
            arr={s:f[s] for s in keys}
            results={s:all_domains(arr[s]) for s in (("before","post","genePost") if birth else ("before","bare","world","post"))}
            results["D"]=np.stack([grade_d(arr["D"][j],c["k"]) for j,c in enumerate(meta["cases"])])
            if birth:
                results["geneD"]=np.stack([grade_d(arr["geneD"][j],c["k"]) for j,c in enumerate(meta["cases"])])
            else:
                cv=[];rd=[];post=[]
                for j,c in enumerate(meta["cases"]):
                    k=c["k"]
                    cv.append(balanced_scores(arr["curve"][j],*regular[k]))
                    if c["method"]=="paired":
                        rd.append(grade_d(arr["rD"][j].swapaxes(0,1),k))
                        post.append(all_domains(arr["rPost"][j].swapaxes(0,1)))
                    else:
                        rd.append(np.full((4,2,6),np.nan));post.append(np.full((4,2,4),np.nan))
                results.update(curve=np.stack(cv),rD=np.stack(rd),rPost=np.stack(post))
                for j,c in enumerate(meta["cases"]):
                    np.testing.assert_allclose(cv[j][:,-1],results["world"][j,:,0,c["k"]],rtol=0,atol=1e-12)
    npz(dest.with_suffix(".npz"),**results)
    save_json(dest,dict(panel=p,life=i,n=len(meta["cases"]),source=meta["sha"],sha=sha(dest.with_suffix(".npz"))))
