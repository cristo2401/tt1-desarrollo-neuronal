"""Budget-matched interventions on replay during the transfer to D."""
import numpy as np
from base64tt import rng
from anatomy53 import padded_memory,select
from ecology63 import transfer_visit
from life53 import Learner
from risk53 import policy

MODES=("normal","selectivo","aleatorio","actual")
def visit_with_replay(world,k,initial,visit,age,mode,draws,counts):
    body=Learner.restore(initial)
    tag,_=body.resolve("inferred",visit.task,k,visit.signature,True)
    bit=age%2;memory=padded_memory(body.rows,bit)
    plan=select(body.body.heads[bit],age,tag,memory,visit.support_x,visit.support_y[:,bit],body.method,policy())
    guard=body.body.commit(plan,tag,age,memory)
    curve=[world.weight(Learner.restore(initial),"alumno",k),np.asarray(body.readout(tag))]
    used=[]
    for t,(x,y) in enumerate(zip(visit.current_x,visit.current_y,strict=True)):
        rows=[body.rows[int(u*len(body.rows))] for u in visit.replay_draw[t]]
        rx,ry,rt=[np.asarray(col) for col in zip(*rows,strict=True)]
        if mode=="selectivo":
            sx=visit.support_x
            error=sx[:,1,None]+sx@np.asarray(body.readout(tag)).T-visit.support_y
            gradient=(error.T@sx)/len(sx)
            old_error=np.column_stack([h.predict_tags(rt,rx) for h in body.body.heads])-ry
            align=(old_error*(rx@gradient.T)).sum(1)
            idx=np.argsort(align,kind="stable")[:4]
            swap=idx[align[idx]<0]
        elif mode=="aleatorio":swap=draws[t,:counts[t]]
        elif mode=="actual":swap=np.arange(8)
        else:swap=np.empty(0,dtype=int)
        used.append(len(swap))
        if len(swap):
            rx[swap],ry[swap],rt[swap]=x[swap],y[swap],tag
        body.body.update(tag,x,y,rx,ry,rt,guard)
        if t+1 in (1,2,4,12):curve.append(np.asarray(body.readout(tag)))
    body.retain(visit,tag)
    return np.stack(curve),world.world_weights(body),used,body.snapshot()

def replay_trial(world,k,cap,state,spec,maps,reference,after):
    curves,worlds,counts=[],[],[]
    for q,mp in enumerate(maps):
        visit=transfer_visit(world,k,spec,mp)
        draws=np.stack([rng("slots",world.panel,world.life,k,cap,q,t).permutation(8) for t in range(12)])
        cv=[];ws=[];num=[];selected=None
        for mode in MODES:
            v,w,n,checkpoint=visit_with_replay(world,k,state,visit,17,mode,draws,selected)
            if mode=="selectivo":selected=n
            if mode=="aleatorio":assert selected==n
            if mode=="normal":
                np.testing.assert_array_equal(reference[q],v);np.testing.assert_array_equal(after[q],w)
                m=Learner.restore(state);m.encounter(visit,17,"inferred",policy(),True)
                assert m.snapshot()==checkpoint
            cv.append(v);ws.append(w);num.append(n)
        curves.append(cv);worlds.append(ws);counts.append(num)
    return np.stack(curves),np.stack(worlds),np.stack(counts)
