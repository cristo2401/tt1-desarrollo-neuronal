"""Paired lesion, portable restoration, teaching and autonomous maturation."""
from collections import defaultdict
import numpy as np
from anatomy53 import body_parameters
from base64tt import rng
from ecology64 import Habitat,Record,accuracy,finished,native_transfer
from ecology62 import assign
from ecology63 import interference,novel_maps,stream_spec,teachers
from engram61 import Writer
from lesions import excise,validate_excision
from life53 import Learner
from recover61 import implant
from refine61 import read_packet,write_packet
from replay64 import replay_trial
from risk53 import policy
from sensors53 import ARITY
from teach63 import teach

ARMS=(("n0","vacio","autonomo"),("n1","vacio","gradual"),("h0","product","autonomo"),("h1","product","gradual"),
      ("grid0","fixed1","autonomo"),("grid1","fixed1","gradual"),("map1","rutas","gradual"),("wrong1","permutado","gradual"),
      ("h_const","product","constante"),("n_const","vacio","constante"))
NAMES=tuple(a[0] for a in ARMS)

def fixed_slot(m,slot,w,tag,mask):
    for bit,h in enumerate(m.body.heads):
        if slot in h.live:h.live[slot]=np.asarray(w[bit],dtype=float).copy()
        else:h.cold[slot]=np.asarray(w[bit],dtype=float).tobytes()
        for t in range(8):
            if (mask>>t)&1:
                assert h.routes.get(t) is None
                h.routes[t]=slot
        h.touched[slot]=max(h.touched.values(),default=-1)+1
        h.check()

def lesion(world,k,cap,parent):
    pupil=Learner.restore(parent)
    pupil.encounter(world.visit("alumno",k,"return"),8,"inferred",policy(),False)
    tag=pupil.router.resolve(k,world.data["alumno",k].signature,False)
    branch=pupil.body.heads[0].routes.get(tag)
    if branch is None:return None,dict(tag=tag,branch=None,eligible=False)
    writer=Writer.before_lesion(pupil,branch,tag,k)
    original=pupil.snapshot()
    before=world.world_weights(pupil)
    packets={a:write_packet(writer,a) for a in ("product","fixed1")}
    perm=rng("shuffle",world.panel,world.life,k,cap).permutation(8)
    for attempt in range(32):
        if np.all(perm!=np.arange(8)):break
        perm=rng("derange",*perm.tolist()).permutation(8)
    else:perm=np.roll(np.arange(8),1)
    packets["permutado"]=packets["product"][:4]+bytes(packets["product"][4+q] for q in perm)
    packets["vacio"]=bytes(12)
    packets["rutas"]=bytes([0,0,writer.routes,0])+bytes(8)
    if pupil.method=="paired":
        excise(pupil,branch);validate_excision(original,pupil.snapshot(),branch)
    else:
        for h in pupil.body.heads:
            if branch in h.live:h.live[branch]=np.zeros(8)
            else:h.cold[branch]=np.zeros(8).tobytes()
            h._unlink(branch);h.touched[branch]=-1;h.check()
    bare=world.world_weights(pupil)
    anchor=accuracy(world,k,before[k],"qual")
    drop=accuracy(world,k,before[k],"damage")-accuracy(world,k,bare[k],"damage")
    eligible=bool(anchor+1e-12>=1/ARITY[k]+.10 and drop+1e-12>=.10)
    evidence=dict(tag=tag,branch=branch,eligible=eligible,anchor=anchor,drop=drop)
    return (pupil.snapshot(),before,bare,packets) if eligible else None,evidence

def receive(snapshot,packet,codec,tag,slot):
    m=Learner.restore(snapshot)
    if codec in ("vacio","rutas"):
        w,mask=np.zeros((2,8)),(1<<tag if codec=="vacio" else packet[2])
    else:w,mask=read_packet(packet,m)
    if m.method=="fixed":fixed_slot(m,slot,w,tag,mask)
    else:implant(m,w,tag,mask)
    return m

def follow(world,k,start,spec,maps):
    m=Learner.restore(start)
    hist=[world.world_weights(m)];params=[body_parameters(m.body)]
    for step,visit in enumerate(interference(world,k,spec)):
        m.encounter(visit,13+step,"inferred",policy(),False)
        hist.append(world.world_weights(m));params.append(body_parameters(m.body))
    delayed=m.snapshot()
    d,post,_=native_transfer(world,k,delayed,spec,maps,17)
    return np.stack(hist),params,delayed,d,post

def generate(job):
    p,i=job
    if finished("traces",p,i):return
    world=Habitat(p,i);record=Record(p,i)
    parents={(method,cap):world.history(method,cap)[0] for method in ("paired","fixed") for cap in (1,2)}
    examined=[];donor_stats=[]
    for k in range(4):
        maps=novel_maps(world,k);donors=teachers(world,k)
        donor_stats.append([{n:t[n] for n in ("id","family","qual","n_qual","n_match")} for t in donors])
        for cap in (1,2):
            spec=stream_spec(world,k,cap,"lesionado")
            for method in ("paired","fixed"):
                data,evidence=lesion(world,k,cap,parents[method,cap])
                case=dict(k=k,cap=cap,method=method,**evidence)
                examined.append(case)
                if data is None:continue
                start,before,bare,packets=data
                tag,slot=evidence["tag"],evidence["branch"]
                assignment=assign(world,k,cap,"lesionado",Learner.restore(start),donors)
                donor=donors[assignment["random"]] if assignment["random"] is not None else None
                curves=defaultdict(list);ends={};memo={};replay=None
                for name,codec,arm in ARMS:
                    applied=arm if donor is not None else "autonomo"
                    key=(packets[codec],applied)
                    if key not in memo:
                        restored=receive(start,packets[codec],codec,tag,slot)
                        new,arr,_=teach(world,k,cap,"lesionado",restored.snapshot(),spec,applied,donor,10)
                        hist,params,delayed,d,post=follow(world,k,new,spec,maps)
                        memo[key]=(arr,hist,params,delayed,d,post,new)
                    arr,hist,params,delayed,d,post,new=memo[key]
                    for a,v in dict(**arr,world=hist,params=params,D=d,post=post).items():curves[a].append(v)
                    # Full native snapshots at teacher withdrawal for restart and independent audits.
                    ends[name]=new
                    if name=="h1" and method=="paired":replay=replay_trial(world,k,cap,delayed,spec,maps,d,post)
                arrays={a:np.stack(v) for a,v in curves.items()}
                if replay is None:
                    replay=(np.full((2,4,6,2,8),np.nan),np.full((2,4,4,2,8),np.nan),np.zeros((2,4,12),dtype=int))
                arrays.update(before=before,bare=bare,rD=replay[0],rPost=replay[1],slots=replay[2],
                              packets=np.stack([np.frombuffer(packets[codec],"u1") for _,codec,_ in ARMS]))
                dom=world.data["alumno",k]
                arrays.update(pool=dom.lids[spec["groups"]],support=dom.lids[spec["support"]],
                              d_support=dom.lids[spec["d_support"]],d_bank=dom.lids[spec["d_bank"]],
                              d_current=dom.lids[spec["d_current"]])
                record.add(dict(**case,assignment=assignment),arrays,dict(bare=start,withdrawal=ends))
    record.save(examined=examined,tasks=world.tasks,maps=[novel_maps(world,k).tolist() for k in range(4)],donors=donor_stats)

if __name__=="__main__":
    import sys
    generate(("64_piloto",int(sys.argv[1])))
