"""The native TT1 world with disjoint damage, selection, and examination roles."""
from collections import defaultdict
import json
from time import perf_counter, process_time
import numpy as np
from base64tt import addr,npz,rng
from ecology62 import Domain,World,equalized,logits
from ecology63 import transfer_visit
from experiment import sha
from life53 import Learner,balanced,rules
from neurodev_galaxy2.durability import load_json,save_json
from risk53 import policy
from sensors53 import ARITY,NATIVE
from sensors64 import bank

class Habitat(World):
    def __init__(self,panel,life,birth=False):
        self.panel,self.life,self.key=panel,life,640000+life
        self.tasks=[2*k+int(rng("task",panel,life,k).integers(2)) for k in range(4)]
        self.maps=rules(panel,self.key)[0]
        self.data,self.lesson_labels={},[]
        for k,task in enumerate(self.tasks):
            for family in (("alumno",) if birth else ("alumno","externo")):
                x,soft,native,ids=bank(panel,life,k,family,"experience")
                lx,_,lnative,lids=bank(panel,life,k,family,"lesson")
                y=self.maps[task][native]
                parts={name:[] for name in ("history","qual","match","damage","selection")}
                for c in range(len(NATIVE[k])):
                    rows=rng("roles",panel,life,k,c).permutation(np.flatnonzero(native==c))
                    cuts=(len(rows)*np.array([.48,.62,.74,.86])).astype(int)
                    for name,col in zip(parts,np.split(rows,cuts),strict=True):parts[name].extend(col)
                for name,v in parts.items():
                    u=rng("order",panel,life,k,name).permutation(v)
                    parts[name]=u if name=="history" else equalized(u,y,ARITY[k])
                groups=np.concatenate(list(parts.values()))
                assert len(np.unique(groups))==len(groups) and not np.intersect1d(ids,lids).size
                self.data[family,k]=Domain(x,soft,y,ids,lx,self.maps[task][lnative],lids,parts,soft[parts["history"]].mean(0))
                if family=="alumno":self.lesson_labels.append(lnative)
                else:assert np.array_equal(lnative,self.lesson_labels[k]) and np.array_equal(ids,self.data["alumno",k].ids)

    def history(self,method,cap,adn=None,initial=None):
        m=Learner(method,cap) if initial is None else Learner.restore(initial)
        order=rng("prior",self.panel,self.life).permutation(4).tolist()
        actions=[]
        for t,k in enumerate(order+order[::-1]):
            ev=m.encounter(self.visit("alumno",k,"prior",t),t,"inferred",adn or policy(),False)
            actions.append(ev["plan"])
        return m.snapshot(),actions

def accuracy(world,k,w,role):
    d=world.data["alumno",k];s=d.parts[role]
    return float(balanced(logits(w,d.x[s],k).argmax(1),d.y[s],ARITY[k]))

def native_transfer(world,k,state,spec,maps,age,adn=None):
    curves,worlds,actions=[],[],[]
    for mp in maps:
        m=Learner.restore(state)
        before=world.weight(m,"alumno",k)
        ev=m.encounter(transfer_visit(world,k,spec,mp),age,"inferred",adn or policy(),True)
        curves.append([before,ev["arrival"],*[ev["steps"][s] for s in ("1","2","4","12")]])
        worlds.append(world.world_weights(m));actions.append(ev["plan"])
    return np.asarray(curves),np.stack(worlds),actions

class Record:
    def __init__(self,panel,life):
        self.panel,self.life=panel,life
        self.data=defaultdict(list);self.cases=[];self.snapshots=[]
        self.clock,self.cpu=perf_counter(),process_time()
    def add(self,case,arrays,snapshot):
        self.cases.append(case);self.snapshots.append(snapshot)
        for name,v in arrays.items():self.data[name].append(v)
    def save(self,**meta):
        f=addr("traces",self.panel,self.life)
        raw=json.dumps(self.snapshots,separators=(",",":"),allow_nan=False).encode()
        npz(f.with_suffix(".npz"),checkpoints=np.frombuffer(raw,"u1"),**{k:np.stack(v) for k,v in self.data.items()})
        save_json(f,dict(panel=self.panel,life=self.life,cases=self.cases,**meta,sha=sha(f.with_suffix(".npz")),
                         cpu_s=process_time()-self.cpu,wall_s=perf_counter()-self.clock))

def finished(group,p,i):
    f=addr(group,p,i)
    if f.exists():
        assert load_json(f)["sha"]==sha(f.with_suffix(".npz"))
        return True
    return False
