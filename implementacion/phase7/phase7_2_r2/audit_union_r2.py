"""Recompute integrated policy choices from the two fitted models and replay saved leagues."""
from collections import Counter
import numpy as np
from design_r2 import OUT,ACTIONS,SETUPS,GROUP,digest,load_json,save_json,read_group,verify,parallel
from player_r2 import Member
from development_r1 import FEATURES as OLD
from worlds_r2 import evaluate
from partial_r2 import play as partial_play
from selector_r2 import predict,decisions
from integration_r2 import IntegratedController,HELD,FAMILIES,SPLITS,ARMS,filepath,simulate,partial_parents
from trials_r2 import bundle

def validate(job):
    w,p,i=job
    rec=read_group(filepath(*job))
    controller=IntegratedController.load()
    events=0
    keys,players,goal=[],[],[]
    for a in ARMS:
        logs=[e for r in rec["rows"] for e in r["arms"][a]["events"]]
        xs=np.asarray([e["x"] for e in logs])
        base=controller.base.indices(xs)
        pred=predict(controller.partial,xs).reshape(-1,2,2)
        util=pred.mean(-1)-1.5*np.maximum(0.,-pred[:,:,0]-2.)
        delta=util[:,0]-np.maximum(0.,util[:,1])
        allowed=xs[:,len(OLD)+2].astype(bool)&~xs[:,len(OLD)+3].astype(bool)
        direct=decisions(pred,1.5,controller.threshold)
        for k,e in enumerate(logs):
            s=e["signals"]
            assert s[0]==ACTIONS[base[k]] and abs(s[1]-delta[k])<1e-10 and s[2]==allowed[k] and s[3]==ACTIONS[direct[k]]
        if a in ("integrado","directo","r2","reusar"):
            expected={"integrado":np.where(allowed&(delta>controller.margin),1,base),"directo":direct,
                      "r2":base,"reusar":np.zeros(len(base),dtype=int)}[a]
            assert [e["choice"] for e in logs]==[ACTIONS[k] for k in expected]
        events+=len(logs)
    for r in rec["rows"]:
        assert r["setup"] in SETUPS
        y=r["arms"]["gemelo_uniforme"]["events"]
        native=r["arms"]["integrado"]["events"]
        assert [e["choice"] for e in y]==[("explorar" if e["choice"]=="copia" else e["choice"]) for e in native]
        for a in ARMS:
            item=r["arms"][a]
            assert len(item["peers"])==8 and len(item["events"])==4
            if "terminal" in item:
                assert digest(item["terminal"])==item["terminal_sha"]
                m=Member.restore(item["terminal"])
                assert m.age==116
                assert all(h.capacity==(1 if r["setup"]=="unica" else 2) for h in m.body.heads)
                for h in m.body.heads:
                    h.check()
                keys.append((r["league"],r["member"]));players.append(m);goal.append(item["scores"][-1])
    expected=(partial_play(p,keys,players,None,"liga_examen") if w=="parcial" else
              evaluate(rec["world"],p,keys,players,"liga_examen"))
    assert np.array_equal(expected,goal)
    replay=i==0 or (i==GROUP and w=="giro")
    if replay:
        assert digest(simulate(job))==digest(rec)
    # Exercise the public entry point on the same initial opportunity as the raw league.
    if i==0:
        if w=="parcial":
            _,_,parents,t,_=partial_parents(p,i)
        else:
            _,_,parents,t,_,_=bundle("liga",rec["world"],p,i)
        for m,tr,row in zip(parents,t,rec["rows"],strict=True):
            event=controller.choose_and_apply(m,tr)
            saved=row["arms"]["integrado"]["events"][0]
            assert all(event[k]==saved[k] for k in ("choice","target","victim","op"))
    return events,len(players),int(replay)

def audit_integration(workers):
    for seal in ("integracion_registro","integrado_congelado_sello","integracion_sello"):
        verify(OUT/(seal+".json"))
    tasks=[(w,p,i) for p in HELD for w in FAMILIES for i in range(0,SPLITS[p],GROUP)]
    result=parallel(validate,tasks,workers)
    out=dict(groups=len(tasks),verified_decisions=sum(r[0] for r in result),
             refrozen_endpoints=sum(r[1] for r in result),full_group_replays=sum(r[2] for r in result),verified=True)
    file=OUT/"integracion_auditoria.json"
    if file.exists():
        if load_json(file)!=out:
            raise ValueError("cambió la auditoría de integración")
    else:
        save_json(file,out)
    return out
