"""New families and separated data roles on top of the native TT1 learner."""
from itertools import permutations
import numpy as np
from base63 import rng
from ecology62 import Domain, World, equalized, logits
from life53 import Learner, Visit, balanced, rules
from risk53 import policy
from sensors53 import ARITY, NATIVE
from sensors63 import FAMILIES, bank

class Environment(World):
    def __init__(self,panel,life,student_only=False):
        self.panel,self.life,self.key=panel,life,630000+life
        self.tasks=[2*k+int(rng("context",panel,life,k).integers(2)) for k in range(4)]
        self.maps=rules(panel,self.key)[0]
        self.data={}
        self.lesson_labels=[]
        for k,task in enumerate(self.tasks):
            for family in (("alumno",) if student_only else FAMILIES):
                x,p,native,ids=bank(panel,life,k,family,"experience")
                lx,_,lnative,lids=bank(panel,life,k,family,"lesson")
                y=self.maps[task][native]
                parts={s:[] for s in ("history","qual","match","damage")}
                for c in range(len(NATIVE[k])):
                    group=rng("roles",panel,life,k,c).permutation(np.flatnonzero(native==c))
                    edges=[int(v*len(group)) for v in (.52,.68,.84)]
                    for name,ix in zip(parts,np.split(group,edges),strict=True): parts[name].extend(ix)
                for name,rows in parts.items():
                    shuffled=rng("probe",panel,life,k,name).permutation(rows)
                    parts[name]=shuffled if name=="history" else equalized(shuffled,y,ARITY[k])
                all_rows=np.concatenate(list(parts.values()))
                assert len(np.unique(all_rows))==len(all_rows) and not np.intersect1d(ids,lids).size
                self.data[family,k]=Domain(x,p,y,ids,lx,self.maps[task][lnative],lids,parts,p[parts["history"]].mean(0))
                if family=="alumno":
                    self.lesson_labels.append(lnative)
                else:
                    student=self.data["alumno",k]
                    assert np.array_equal(student.ids,ids) and np.array_equal(student.lids,lids)
                    assert np.array_equal(student.y,y) and np.array_equal(self.lesson_labels[k],lnative)

def teachers(world,k):
    donors=[]
    for i,family in enumerate(("alumno","alumno","externo","externo")):
        d=world.data[family,k]
        m=Learner("paired",2)
        for tick,dom in enumerate(((k+1+i%2)%4,k,k,k)):
            m.encounter(world.visit(family,dom,"teacher",k,i,tick),tick,"inferred",policy(),False)
        w=world.weight(m,family,k)
        iq,im=d.parts["qual"],d.parts["match"]
        pred=logits(w,d.x[iq],k).argmax(1)
        donors.append(dict(id=i,family=family,qual=balanced(pred,d.y[iq],ARITY[k]),n_qual=len(iq),n_match=len(im),
                           match_pred=logits(w,d.x[im],k).argmax(1),weights=w,checkpoint=m.snapshot()))
    return donors

def structure(mapping):
    return np.equal.outer(mapping,mapping).tobytes()

def novel_maps(world,k):
    a=world.maps[world.tasks[k]]
    arity=ARITY[k]
    forbidden={structure(x) for x in world.maps if len(x)==len(a) and len(np.unique(x))==arity}
    random=rng("novel rule",world.panel,world.life,k)
    swaps=[(i,j) for i in range(len(a)) for j in range(i) if a[i]!=a[j]]
    near=None
    for q in random.permutation(len(swaps)):
        i,j=swaps[q]
        b=a.copy();b[[i,j]]=b[[j,i]]
        if structure(b) not in forbidden:
            near=b;break
    if near is None: raise ValueError("No admissible near rule")
    forbidden.add(structure(near))
    perm=np.array(list(permutations(range(arity))))
    candidates=np.stack([random.permutation(a) for _ in range(256)])
    valid=np.array([structure(g) not in forbidden for g in candidates])
    if not valid.any(): raise ValueError("No admissible far rule")
    candidates=candidates[valid]
    best_agreement=(perm[:,candidates]==a).sum(-1).max(0)
    distance=np.abs((candidates==a).mean(1)-1/arity)
    best=np.lexsort((np.arange(len(candidates)),distance,best_agreement))[0]
    far=candidates[best]
    return np.stack([near,far])

def stream_spec(world,k,cap,status):
    d=world.data["alumno",k]
    r=rng("stream",world.panel,world.life,k,cap,status)
    indices=r.permutation(len(d.lids))
    if len(indices)<272: raise ValueError("Insufficient distinct instructional and transfer IDs")
    groups=indices[:144].reshape(6,2,12)
    support=indices[144:168].reshape(3,8)
    d_support,d_bank=indices[168:176],indices[176:272]
    current=np.concatenate([d_bank[:64],r.choice(d_bank,128)]).reshape(12,16)
    others=r.permutation([t for t in range(4) if t!=k]).tolist()
    return dict(groups=groups,support=support,rails=r.integers(2,size=6),pulse=int(r.integers(2)),
                draw=r.random((6,8)),reservoir=r.random((3,32)),others=others+others[:1],
                d_support=d_support,d_bank=d_bank,d_current=current,d_draw=r.random((12,8)),d_reservoir=r.random(192))

def interference(world,k,spec):
    return [world.visit("alumno",q,"interference",k,i) for i,q in enumerate(spec["others"])]

def transfer_visit(world,k,spec,mapping):
    from anatomy53 import CODES
    d=world.data["alumno",k]
    s,x=spec["d_support"],spec["d_current"]
    bits=CODES[ARITY[k]][mapping[world.lesson_labels[k]]]
    return Visit(2*k+1-(world.tasks[k]%2),k,d.signature,d.lx[s],bits[s],d.lx[x],bits[x],
                 spec["d_draw"],spec["d_reservoir"],d.lids[s].tolist())
