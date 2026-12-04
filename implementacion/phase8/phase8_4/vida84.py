"""Vida limpia, exámenes ciegos y ensayo auxiliar de conservación."""
from collections import Counter
from hashlib import sha256

import numpy as np
from arena72 import Ticket, field, play
from banks80 import preview,survey_on,view
from base72 import digest,load_json,sha,worker_lock
from birth80 import Child
from canales83 import ArrowWorld
from development_r1 import physical
from diseno81 import commit
from neurodev_phase4.genome.representation import TypedGenome
from vida81 import arrow_cue,exam as arrow_exam,train_arrows
from vidas_r4 import checkpoint
from diseno84 import AUX,CUTS,OUT,RIVALS,TAGS,VERSION,indices,key,scout_index


def stream(seeds,p,side,exam):
    rows=[]
    for i,root in enumerate(indices(p,side,exam)):
        scout=scout_index(p,side,exam,i)
        for seat in (0,1):
            rows.append(dict(root=root,scout=scout,seat=seat,rival=RIVALS[i%4],seed=seeds[root],
                        actor=key("actor",p,side,exam,root,seat),opponent=key("rival",p,side,exam,root,seat),
                        scout_seed=seeds[scout],scout_actor=key("lector",p,side,exam,root,seat),
                        scout_opponent=key("lector-rival",p,side,exam,root,seat)))
    return rows


def portable(models,rows,batch,run):
    rivals=[x["rival"] for x in rows]
    return run(models,rivals,batch)


class PublicArena:
    """Dos secuencias de mapas y un único banco fijo de examen por corrida y lado."""
    def __init__(self,seeds,p,side):
        self.banks=[stream(seeds,p,side,exam) for exam in (False,True)]
        self.decks=[]
        self.cues=[]
        for rows in self.banks:
            batch=[Ticket(key("layout-publico",x["seed"]),x["seat"],x["actor"],x["opponent"]) for x in rows]
            scouts=[Ticket(key("layout-publico",x["scout_seed"]),x["seat"],x["scout_actor"],x["scout_opponent"]) for x in rows]
            cues,_=survey_on(field(scouts,"normal"),scouts,[x["rival"] for x in rows])
            self.decks.append(batch)
            self.cues.append([tuple(map(float,c)) for c in cues])

    def practice(self,children,active,e):
        cue=self.cues[0][e]
        events=[c.begin_cue(cue) if train else None for c,train in zip(children,active,strict=True)]
        models=[view(c,cue) if a else preview(c,cue) for c,a in zip(children,active,strict=True)]
        margins,tapes,traces=play(models,[self.banks[0][e]["rival"]]*len(models),
                                  [self.decks[0][e]]*len(models),record=True)
        return consume(children,active,traces,cue,events,margins,tapes)

    def exam(self,children):
        rows=self.banks[1]
        models=[preview(c,cue) for c in children for cue in self.cues[1]]
        margins,tapes=play(models,[r["rival"] for r in rows]*len(children),self.decks[1]*len(children),tape=True)
        return exam_record(margins,tapes,len(children))


def consume(children,active,traces,cue,events,margins,tapes):
    actions=[]
    for c,a,tr,entry in zip(children,active,traces,events,strict=True):
        ops=[]
        if a:
            tr["signature"]=np.asarray(cue)
            tag=int(tr["tag"][0])
            ops.append("rama/"+str(c.member.body.heads[0].routes[tag]))
            end=c.finish(tr)
            for phase,event in (("entrada",entry),("cierre",end)):
                if event:
                    ops.append(phase+"/"+str(event["action"][0]))
        actions.append(ops)
    return dict(margins=np.asarray(margins).astype(int).tolist(),tape=sha256(np.ascontiguousarray(tapes).tobytes()).hexdigest(),
                ops=actions)


def exam_record(margins,tapes,size):
    margins=np.asarray(margins).reshape(size,32)
    acts=np.ascontiguousarray(tapes).reshape(size,32,-1)
    return dict(margins=margins.astype(int).tolist(),tapes=[sha256(v.tobytes()).hexdigest() for v in acts])


def births(row):
    children,names,active=[],[],[]
    for tag in TAGS:
        for j,record in enumerate(row["genes"][tag]):
            # Cada gemelo de una plaza comparte nacimiento, sin copiar su cuerpo.
            c=Child(TypedGenome.from_dict(record),key("nace",row["p"],row["side"],j))
            assert c.member.age==0 and not c.member.memory and not c.cards.rows
            assert all(not h.cold and not h.common.any() and not h.live[0].any() for h in c.member.body.heads)
            children.append(c)
            names.append(tag)
            active.append(tag!="congelado")
    return children,names,active


def memory_world(p,side):
    return ArrowWorld(f"{VERSION}/habilidades/{p}/{side}",p,"flechas",(0,2),key("habilidad",p,side))


def arrow_train(w,group,task,block,e):
    cue=arrow_cue(w,"clara",task,block,"practica",e//8)
    for c in group:
        c.begin_cue(cue)
    traces=train_arrows(w,block,e,task,cue,[view(c,cue) for c in group])
    for c,tr in zip(group,traces,strict=True):
        c.finish(tr)


def reference(w,group):
    return [[r["score"] for r in arrow_exam(w,"clara",0,0,task,group)] for task in (0,2)]


def warm(w,group):
    for block,task in enumerate((0,2)):
        for e in range(48):
            arrow_train(w,group,task,block,e)
    return reference(w,group)


def repair(w,group):
    values=[]
    for e in range(25):
        if e%4==0:
            values.append(reference(w,group)[0])
        if e<24:
            arrow_train(w,group,0,2,e)
    return values


def segment(engine,children,active,lo,hi):
    rows=[]; training=[]
    if lo==0:
        rows.append(engine.exam(children))
    for e in range(lo,hi):
        training.append(engine.practice(children,active,e))
        if (e+1)%4==0:
            rows.append(engine.exam(children))
    return dict(lo=lo,hi=hi,reads=rows,training=training,end=[c.sealed() for c in children],
                size=[physical(c.member) for c in children])


def run_lot(job):
    p,side,stamp=job
    from adaptador84 import engine_for
    row=load_json(OUT/"cohortes.json")["rows"][2*p+side]
    folder=OUT/"vidas"/f"l{p:02d}"/f"lado{side}"
    with worker_lock(folder/"grupo.lock"):
        children,names,active=births(row)
        natals=[digest(c.sealed()) for c in children]
        wi=memory_world(p,side)
        aux=[i for i,tag in enumerate(names) if tag in AUX]
        pre=warm(wi,[children[i] for i in aux])
        engine=engine_for(p,side)
        contract=digest([stamp,p,side,row,natals,pre])
        previous=None
        for lo in range(0,96,24):
            raw,previous=checkpoint(folder,f"b{lo//24}",contract,previous,
                                    lambda:segment(engine,children,active,lo,lo+24))
            children=[Child.rehydrate(c) for c in raw["end"]]
        mem=[children[i] for i in aux]
        post=reference(wi,mem)
        values=repair(wi,mem)
        dst=folder/"resumen.json"
        commit(dst,dict(source=stamp,contract=contract,chain=previous,p=p,side=side,
                        births=natals,arms=names,pre=pre,post=post,return_a=values))
    return str(dst.relative_to(OUT))
