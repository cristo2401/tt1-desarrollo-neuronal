"""Public actors, hidden payoff rule and common exams. The learner receives only legal game traces."""
import numpy as np
from arena72 import freeze,play
from games_r1 import cue_actor,cue_board,randoms,EYE,points
from trials_r1 import names
from design_r2 import PAIRS,ticket

def target(world,arrow,cue):
    if world=="opuesta":
        turn=2
    elif world=="continua":
        turn=0
    elif world=="giro":
        # The evaluation distribution also includes both orientations, fixed per league by caller.
        turn=1
    elif world=="giro_izq":
        turn=3
    else:
        raise ValueError(world)
    return (arrow+turn*cue)%4

def match(world,left,right,batch,mode,record=False):
    if world=="morpho":
        val=play(left,right,batch,record=record)
        return (val[0],val[2],None) if record else (val,[],None)
    arrows,cues=cue_board(batch,mode)
    opponent_arrows=(arrows+2)%4
    keys=np.array([v.actor for v in batch],dtype=np.uint64)
    opponent_keys=np.array([v.rival for v in batch],dtype=np.uint64)
    a,data=cue_actor(left,arrows,cues,keys,record)
    reference=np.array([isinstance(r,str) and r=="referencia" for r in right],dtype=bool)
    # Actor and opponent are run on the same public inputs under every reward rule.
    rivals=["azar" if ref else v for v,ref in zip(right,reference,strict=True)]
    b,_=cue_actor(rivals,opponent_arrows,cues,opponent_keys,False)
    truths=target(world,arrows,cues)
    other_truths=(truths+2)%4
    if reference.any():
        r=reference
        b[r]=np.where(randoms(opponent_keys[r])<.55,other_truths[r],(other_truths[r]+2)%4)
    correct=a==truths
    rewards=correct.astype(np.int8)-(b==other_truths).astype(np.int8)
    stats=np.column_stack([(correct&(cues==j)).sum(1) for j in (0,1)]+[(cues==j).sum(1) for j in (0,1)])
    tr=[]
    if record:
        x,z,p,tags=data
        for i in range(len(a)):
            tr.append(dict(x=x[i],z=z[i],p=p[i],tag=tags[i],action=a[i],reward=rewards[i],
                           signature=EYE[cues[i]].mean(0)))
    return rewards.sum(1),tr,stats

def practice(world,panel,keys,players,rivals,stream,episode,mode):
    batch=[ticket(world,panel,i,j,stream,episode//2,episode%2) for i,j in keys]
    return match(world,[freeze(m) for m in players],rivals,batch,mode,True)[1]

def evaluate(world,panel,keys,players,stream):
    left,right,batch=[],[],[]
    roles=("A","B") if world=="morpho" else ("mixta",)
    for (i,j),m in zip(keys,players,strict=True):
        view=freeze(m)
        for role in roles:
            for k in range(PAIRS):
                for s in (0,1):
                    left.append(view)
                    right.append(names((i,j),role) if world=="morpho" else "referencia")
                    batch.append(ticket(world,panel,i,j,stream+"_"+role,k,s))
    margin,_,stats=match(world,left,right,batch,"mixta")
    if world=="morpho":
        pts=points(margin).reshape(len(keys),2,-1).mean(-1)
        return np.column_stack((pts,pts.mean(1)))
    totals=stats.reshape(len(keys),-1,4).sum(1)
    return np.column_stack((100*totals[:,:2]/totals[:,2:],points(margin).reshape(len(keys),-1).mean(1)))

def crossplay(world,panel,keys,focals,opponents):
    left,right,batch=[],[],[]
    for (i,j),m,v in zip(keys,focals,opponents,strict=True):
        focal,peer=freeze(m),freeze(v)
        for k in range(PAIRS):
            for s in (0,1):
                left.append(focal)
                right.append(peer)
                batch.append(ticket(world,panel,i,j,"cruce_final",k,s))
    # Both learning schedules have already stopped, and both seats use the same shared worlds.
    margins,_,_=match(world,left,right,batch,"mixta")
    return points(margins).reshape(len(keys),-1).mean(1)
