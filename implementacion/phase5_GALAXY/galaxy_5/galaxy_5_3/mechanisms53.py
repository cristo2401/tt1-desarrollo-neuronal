"""Descriptive frozen interventions and recovery on identical dynamic target scores for the fixed bank."""
from collections import Counter
import numpy as np

from anatomy53 import CODES
from analysis53 import name
from common53 import ART,ROOT,PANELS,N,check,interval,ratio
from campaign_r8 import seal
from life53 import CAPS,MODES,Learner,balanced,judge_targets
from neurodev_galaxy2.durability import load_json,save_json,worker_lock


def measure(body,tag,x,y,k,cold):
    logits=np.column_stack([m.predict(tag,x,cold=cold) for m in body.heads])
    return balanced((logits@CODES[k].T).argmax(1),y,k)


def run():
    out=ROOT/"analysis"
    with worker_lock(out/".mechanisms.lock"):
        end=out/"mechanisms_seal.json"
        if end.exists():
            check(end);return
        source=ART/"complete.json";check(source)
        result={}
        for p in PANELS:
            result[p]={}
            for mode in MODES:
                groups=[]
                for i in range(N):
                    judges=judge_targets(p,i);counts=Counter()
                    for cap in CAPS:
                        file=name(p,i,cap,mode)
                        rec=load_json(ART/"decisions"/file)["arms"]["paired"]
                        scored=load_json(ART/"scores"/file)["arms"]
                        body=Learner.restore(rec["checkpoint"]).body
                        for row in rec["inference"]:
                            t,tag=row["task"],row["tag"];x,y,k,_=judges[t]
                            alt=tag^1
                            if tag not in body.heads[0].routes or alt not in body.heads[0].routes:alt=tag
                            ordinary=measure(body,tag,x,y,k,True)
                            noarchive=measure(body,tag,x,y,k,False)
                            swap=measure(body,alt,x,y,k,True)
                            counts.update(tasks=1,route_gain=ordinary-swap,archive_gain=ordinary-noarchive,
                                swap_changed=int(body.heads[0].routes.get(tag)!=body.heads[0].routes.get(alt)),
                                read_archive=int(body.heads[0].routes.get(tag) in body.heads[0].cold))
                            orig=scored["paired"]["tasks"][t]
                            assert abs(ordinary-orig["retention"])<1e-12
                            if not orig["anchor"]:continue
                            counts["anchors"]+=1
                            for method in ("paired","fixed"):
                                z=scored[method]["tasks"][t]["recovery"]["continued"]
                                checks=[(0,max(z["pre"],z["arrival"])),*[(int(step),acc) for step,acc in z["by_step"].items()]]
                                hit=min((step for step,acc in checks if acc>=orig["last"]-.02),default=None)
                                counts[method+"_examples"]+=16*(12 if hit is None else hit)
                                counts[method+"_restored"]+=int(hit is not None)
                                if method=="paired":assert hit==z["step"]
                    groups.append(counts)
                def v(k):return np.asarray([g[k] for g in groups])
                means={key:interval(v(key)/v("tasks")) for key in ("route_gain","archive_gain","swap_changed","read_archive")}
                recovery={key:ratio(v("paired_"+key)-v("fixed_"+key),v("anchors")) for key in ("examples","restored")}
                result[p][mode]=dict(**means,common_anchor_dynamic_minus_fixed=recovery,tasks=int(v("tasks").sum()),
                                     anchors=int(v("anchors").sum()),lineages=[dict(g) for g in groups])
        path=out/"mechanisms.json";save_json(path,dict(descriptive=True,panels=result))
        seal(end,[source,path,ROOT/"mechanisms53.py"]);print("Intervenciones del checkpoint verificadas.")


if __name__=="__main__":
    run()
