"""Replay physical updates and label-free routing, reconstruct the raw judges and recompute the closure contrast."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import numpy as np
import torch
from active_r10 import observed_cells
from analysis53 import name
from anatomy53 import CODES
from arena_r13 import EVAL_IDS,judge,schedule,sensor_roles,series,PUBLIC
from campaign_r8 import seal
from common53 import ROOT,ART,N,PANELS,check,seed
from development import Plan,commit,update,menu
from followup_r12 import continue_path
from fork_r13 import reference_path,other_future
from life53 import CAPS,DOMAINS,METHODS,MODES,environment,judge_targets
from neurodev_galaxy2.durability import load_checkpoint,load_json,save_json,worker_lock
from organism import Organism
from risk53 import OFFSET,OUT as RISK,banks as risk_banks,policy
from sensors53 import NATIVE,OUT as SENSOR,banks,dataset,weightpath
from sensor_entry53 import ReproducibleReader
from train_r12 import WORKERS,configure
from trajectory_r12 import score as historic_score


def confusion(w,x,y,k):
    logits=x[:,1,None]+x@np.asarray(w).T
    prediction=((logits[:,None]-CODES[k][None])**2).sum(2).argmin(1)
    matrix=np.bincount(k*y+prediction,minlength=k*k).reshape(k,k)
    return float(np.mean(matrix.diagonal()/matrix.sum(1)))


class Rebuild:
    def __init__(self,method,cap):
        self.kind=method; self.heads=[Organism(cap,"fixed" if method in ("fixed","fixed_trial","single") else "dynamic") for _ in (0,1)]
        self.prototypes={};self.size=0;self.memory=[]

    def tag(self,mode,task,domain,signature,train):
        keys=sorted(k for k in self.prototypes if k//2==domain)
        distances=[.5*np.abs(self.prototypes[k][1]-signature).sum() for k in keys]
        if not keys:found=domain*2
        elif train and len(keys)==1 and distances[0]>.18:found=domain*2+1
        else:found=keys[np.argmin(distances)]
        if train:
            n,old=self.prototypes.get(found,(0,signature))
            self.prototypes[found]=(n+1,(old*n+signature)/(n+1))
        return (task if mode=="known" else found),found

    def weights(self,tag):
        return [m.common+(0 if m.weights(m.routes.get(tag)) is None else m.weights(m.routes[tag])) for m in self.heads]

    def verify_state(self,s):
        assert s["method"]==self.kind and s["total"]==self.size and len(s["replay"])==len(self.memory)
        for actual,expected in zip(self.memory,s["replay"],strict=True):
            for a,b in zip(actual,expected,strict=True):np.testing.assert_array_equal(a,b)
        for k,(n,v) in self.prototypes.items():
            assert n==s["router"][str(k)][0];np.testing.assert_allclose(v,s["router"][str(k)][1])
        for m,rec in zip(self.heads,s["body"],strict=True):
            obj=Organism.restore(rec)
            assert (m.serial,m.routes,m.touched,set(m.live),set(m.cold))==(obj.serial,obj.routes,obj.touched,set(obj.live),set(obj.cold))
            np.testing.assert_allclose(m.common,obj.common,rtol=0,atol=2e-11)
            for k in m.touched:np.testing.assert_allclose(m.weights(k),obj.weights(k),rtol=0,atol=2e-11)

    def encounter(self,v,t,mode,row,count,reselect):
        assert row["task"]==v.task and row["support"]==v.evidence_ids and len(set(v.evidence_ids))==8
        tag,found=self.tag(mode,v.task,v.domain,v.signature,True)
        assert row["tag"]==tag and row["inferred"]==found
        np.testing.assert_allclose(self.weights(tag),row["before"],rtol=0,atol=2e-11)
        act=Plan.unpack(row["plan"])
        if self.memory:
            mx,my,mt=(np.asarray(col) for col in zip(*self.memory,strict=True))
        else:
            mx,my,mt=np.empty((0,8)),np.empty((0,2)),np.empty(0,dtype=int)
        if reselect and self.kind in ("paired","risk","no_replay"):
            ctl=policy();b=t%2
            f=menu(ctl.native.acquisition,self.heads[b],t,tag,(mx,my[:,b],mt),(v.support_x,v.support_y[:,b]))
            a,s=ctl.choose(f);assert f.plans[s if self.kind=="risk" else a]==act
            count["unmodified_r13_reselections"]+=1
        guards=[]
        for b,m in enumerate(self.heads):
            assert act.action in m.actions()
            guards.append(commit(m,act,tag,t,(mx,my[:,b],mt)))
        np.testing.assert_allclose(self.weights(tag),row["arrival"],rtol=0,atol=2e-11)
        for h in range(12):
            x,y=v.current_x[h],v.current_y[h]
            if self.memory:
                ix=(v.replay_draw[h]*len(mt)).astype(int);rx,ry,rt=mx[ix],my[ix],mt[ix]
            else:
                rx,ry,rt=x[:8],y[:8],np.full(8,tag)
            for b,m in enumerate(self.heads):
                update(m,tag,(x,y[:,b],rx,ry[:,b],rt),guards[b])
            if str(h+1) in row["steps"]:
                np.testing.assert_allclose(self.weights(tag),row["steps"][str(h+1)],rtol=0,atol=2e-11)
                count["readout_checkpoints"]+=1
        if self.kind!="no_replay":
            for ix,u in enumerate(v.reservoir_draw):
                slot=self.size if self.size<48 else int(u*(self.size+1))
                self.size+=1
                if slot<48:
                    val=(v.current_x.reshape(-1,8)[ix],v.current_y.reshape(-1,2)[ix],tag)
                    if slot==len(self.memory): self.memory.append(val)
                    else:self.memory[slot]=val
        assert row["replay"]==len(self.memory)
        count["decisions"]+=1;count["paid_label_receipts"]+=len(row["support"]);count["two_head_updates"]+=12


def replay_track(method,cap,mode,track,env,stats,judge_info,count,reselect):
    import copy
    m=Rebuild(method,cap)
    for t,v in enumerate(env[0]):m.encounter(v,t,mode,track["learning"][t],count,reselect)
    m.verify_state(track["checkpoint"])
    for (task,k,sig),r in zip(env[1],track["inference"],strict=True):
        tag,found=m.tag(mode,task,k,sig,False)
        assert (task,tag,found)==(r["task"],r["tag"],r["inferred"])
        np.testing.assert_allclose(m.weights(tag),r["weights"],rtol=0,atol=2e-11)
        count["frozen_inferences"]+=1
    clone=copy.deepcopy(m)
    for part in clone.heads:
        part.common=np.zeros(8)
        part.live={k:np.zeros(8) for k in part.live};part.cold={k:np.zeros(8).tobytes() for k in part.cold}
    for key,body,offset in (("continued",m,24),("zeroed",clone,24),("scratch",Rebuild(method,cap),0)):
        for t,v in enumerate(env[2]):body.encounter(v,offset+t,mode,track["recovery"][key][t],count,reselect)
    m.verify_state(track["final"])
    retention=[];acquire=[]
    for task,(x,y,k,_) in enumerate(judge_info):
        def grade(w):return confusion(w,x,y,k)
        moments=[r for r in track["learning"] if r["task"]==task]
        r=stats["tasks"][task];last=grade(moments[-1]["steps"]["12"])
        froze=next(w for w in track["inference"] if w["task"]==task)
        actual=grade(froze["weights"])
        retention.append(actual);acquire.append(grade(moments[0]["steps"]["12"]))
        assert last==r["last"] and actual==r["retention"] and r["anchor"]==(last>=1/k+.1)
        for key,records in track["recovery"].items():
            a=next(row for row in records if row["task"]==task)
            seen=[(0,grade(a["before"])),(0,grade(a["arrival"])),*[(int(i),grade(w)) for i,w in a["steps"].items()]]
            reached=min((t for t,val in seen if val>=last-.02),default=None)
            j=r["recovery"][key]
            assert reached==j["step"] and j["restored"]==(reached is not None)
            assert j["examples"]==16*(12 if reached is None else reached)
            count["audited_recovery_curves"]+=1
    return [float(np.mean(retention)),float(np.mean(acquire))]


def audit_life(job):
    p,i=job;env=environment(p,i);judges=judge_targets(p,i)
    count=Counter();v={}
    for mode in MODES:
        z=[]
        for cap in CAPS:
            f=name(p,i,cap,mode);tr=load_json(ART/"decisions"/f);sc=load_json(ART/"scores"/f)
            for key,value in (("panel",p),("life",i),("capacity",cap),("mode",mode)):
                assert tr[key]==sc[key]==value
            actual={}
            for method,track in tr["arms"].items():
                actual[method]=replay_track(method,cap,mode,track,env,sc["arms"][method],judges,count,
                                             cap==2 and i%6==0)
            z.append(np.subtract(actual["paired"],actual["fixed"]))
        v[mode]=np.mean(z,axis=0).tolist()
    return dict(panel=p,life=i,counts=dict(count),contrasts=v)


def audit_risk(rid):
    ctl=policy();acq=ctl.native.acquisition
    counts=Counter();totals={}
    for panel in ("main","replica"):
        tally=Counter()
        bank=risk_banks(rid,tuple(sensor_roles(series(panel),(*PUBLIC,"judge","witness"))))
        s=schedule(rid,0,"EVAL",panel,OFFSET,bank)
        judges=[judge(rid,0,"EVAL",panel,OFFSET,bank,k,512) for k in ("judge","witness")]
        paid,refs=reference_path(acq,s.events,2)
        for rep in (0,1):
            name_=f"{rid}_{panel}_{rep}.json"
            public=load_json(RISK/"decisions"/name_)["rows"];scored=load_json(RISK/"scores"/name_)["rows"]
            prefix=[];m=Organism(2,"dynamic")
            for d,r in zip(public,scored,strict=True):
                assert d=={k:v for k,v in r.items() if k!="j"}
                y=np.asarray(r["j"]);protect=np.array([p["protect"] for p in r["plans"]])
                counts["risk_futures"]+=y.size;counts["risk_states"]+=1
                if protect.any():
                    dif=y[protect].max(0)-y[~protect].max(0)
                    pos,neg=bool(min(dif)>=.01),bool(max(dif)<=-.01)
                    tally.update(positive=int(pos),negative=int(neg))
                    for method in ("base","safe"):
                        tally[method+"_hits"]+=int(pos and protect[r[method]])
                        tally[method+"_false"]+=int(neg and protect[r[method]])
                if (rep,r["o"],r["c"])!=(0,0,2):continue
                t=r["t"];v=s.events[t];e=v.stream
                fr=menu(acq,m,t,e.task,e.memory,paid[t].presented(v.pool_x))
                assert [p.pack() for p in fr.plans]==r["plans"] and ctl.choose(fr)==(r["base"],r["safe"])
                if t in (3,8,11):
                    alt=other_future(acq,s,t,bank,paid,refs,2)
                    for k,(events,support) in enumerate(((s.events,paid),alt)):
                        for j,plan in enumerate(fr.plans):
                            tail=continue_path(m,ctl.native.historic,events,support,t,(plan,fr.novel),"r11")
                            calculated=historic_score(prefix+tail,2,s.identities,judges[k])["metrics"]["J"]
                            np.testing.assert_allclose(calculated,y[j,k],atol=1e-13,rtol=0)
                            counts["risk_full_replays"]+=1
                a=fr.plans[r["parent"]]
                from development import advance
                g=commit(m,a,e.task,t,e.memory);advance(m,e,g,end=4);fourth=m.snapshot()
                advance(m,e,g,first=4)
                prefix.append(dict(task=e.task,plan=a.pack(),indices=paid[t].indices,labels=paid[t].labels,novel=fr.novel,
                                   fourth=fourth,post=m.snapshot()))
        totals[panel]=dict(tally)
    return dict(counts=dict(counts),panels=totals)


@torch.inference_mode()
def check_readers(device):
    counts=Counter();maxerror=0.
    for k,d in enumerate(DOMAINS):
        x,y,indices=dataset(k)
        for p in PANELS:
            for i in range(N):
                m=ReproducibleReader(d,len(NATIVE[k])).to(device).eval()
                m.load_state_dict(load_checkpoint(weightpath(p,i,k),device=torch.device(device))["state"])
                counts["sensor_checkpoints"]+=1
                for role in ("public","judges"):
                    ix=indices[p if role=="public" else "judge_"+p]
                    rec=load_checkpoint(SENSOR/role/f"{p}_{i}_{k}.json",device=torch.device("cpu"))
                    np.testing.assert_array_equal(rec["ids"].numpy(),ix);np.testing.assert_array_equal(rec["y"].numpy(),y[ix])
                    actual=torch.cat([m(a.float().to(device)).softmax(1).cpu() for a in x[ix].split(256)]).numpy()
                    old=rec["prob"].numpy()
                    maxerror=max(maxerror,float(abs(actual-old).max()))
                    np.testing.assert_array_equal(old.argmax(1),actual.argmax(1))
                    counts[role+"_raw_predictions"]+=len(ix)
    assert maxerror<1e-5
    return dict(max_error=maxerror,**dict(counts))


def run():
    device=configure()
    out=ROOT/"analysis"
    with worker_lock(out/".verify.lock"):
        end=out/"verified.json"
        if end.exists():
            check(end);print("Auditoría 5.3 verificada.");return
        for path in (ART/"complete.json",ART/"design.json",ART/"decisions_seal.json",SENSOR/"fit_seal.json",
                     SENSOR/"judges_seal.json",RISK/"complete.json",RISK/"decisions_seal.json"):
            check(path)
        for seal_path,sensors in ((ART/"decisions_seal.json",list((SENSOR/"judges").glob("*.json"))),
                                  (RISK/"decisions_seal.json",list((RISK/"sensors"/"A_judge").glob("*.json"))+
                                   list((RISK/"sensors"/"B_judge").glob("*.json"))+
                                   list((RISK/"sensors"/"A_witness").glob("*.json"))+list((RISK/"sensors"/"B_witness").glob("*.json")))):
            assert seal_path.stat().st_mtime_ns<=min(p.stat().st_mtime_ns for p in sensors)
        with ProcessPoolExecutor(max_workers=WORKERS,mp_context=mp.get_context("spawn")) as pool:
            lives=list(pool.map(audit_life,[(p,i) for p in PANELS for i in range(N)]))
            risks=list(pool.map(audit_risk,EVAL_IDS))
        total=Counter()
        for result in [*lives,*risks]:total.update(result["counts"])
        original=load_json(ART/"summary.json");risk=load_json(RISK/"summary.json")
        for p in PANELS:
            rows=[r for r in lives if r["panel"]==p]
            for mode in MODES:
                arr=np.array([r["contrasts"][mode] for r in rows])
                ix=np.random.default_rng(seed("paired 20000")).integers(0,N,(20000,N))
                official=original["panels"][p]["modes"][mode]["contrasts"]["fixed"]
                for col,k in enumerate(("retention","acquire")):
                    ci=np.quantile(arr[ix,col].mean(1),[.025,.975])
                    np.testing.assert_allclose([arr[:,col].mean(),*ci],[official[k]["mean"],*official[k]["ci"]],atol=1e-13,rtol=0)
            key="main" if p=="principal" else "replica"
            c=Counter()
            for r in risks:c.update(r["panels"][key])
            assert all(v==risk["panels"][key]["counts"].get(k,0) for k,v in c.items())
        assert total["decisions"]==55296 and total["frozen_inferences"]==9216 and total["risk_states"]==4608
        raw=check_readers(device)
        path=out/"verification.json";save_json(path,dict(counts=dict(total),raw=raw,lives=lives,risk=risks))
        seal(end,[ART/"complete.json",RISK/"complete.json",path,ROOT/"verify53.py"])
        print(dict(counts=total,raw=raw),flush=True)


if __name__=="__main__":
    run()
