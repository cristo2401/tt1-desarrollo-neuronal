"""Positive/negative game controls and a tabular learner with only competitive reward."""
import numpy as np
from design_r1 import seed,ticket
from games_r1 import OPPOSITE,cue_board,cue_match,score_moves

def calibration():
    batch=[ticket("consigna","calibracion",i,0,"prueba",0,s) for i in range(128) for s in (0,1)]
    rates={}
    for name in ("informado","invertido","seguir","invertir","azar"):
        _,_,st=cue_match([name]*len(batch),["referencia"]*len(batch),batch,"mixta")
        rates[name]=(100*st[:,:2].sum(0)/st[:,2:].sum(0)).tolist()
    # Two trained tables, identical explorations and payoff definition. The blind one pools cue states.
    learned=[]
    for i in range(32):
        rng=np.random.default_rng(seed("aprendiz_calibracion",i))
        qs=np.zeros((2,2,4,4))
        counts=np.zeros_like(qs)
        for e in range(32):
            t=[ticket("consigna","calibracion",i,1,"entrenar",e,0)]
            arr,cue=cue_board(t,"mixta")
            for a,c in zip(arr[0],cue[0],strict=True):
                u,ran,other=rng.random(),rng.integers(4),rng.integers(4)
                for k in (0,1):
                    s=c if k==0 else 0
                    chosen=ran if u<.35 else int(qs[k,s,a].argmax())
                    target=a if c==0 else OPPOSITE[a]
                    r=int(chosen==target)-int(other==target)
                    counts[k,s,a,chosen]+=1
                    qs[k,s,a,chosen]+=(r-qs[k,s,a,chosen])/counts[k,s,a,chosen]
        ev=[ticket("consigna","calibracion",i,1,"examinar",e,0) for e in range(16)]
        a,c=cue_board(ev,"mixta")
        known=qs[0,c,a].argmax(-1)
        blind=qs[1,0,a].argmax(-1)
        flip=qs[0,1-c,a].argmax(-1)
        learned.append([100*score_moves(a,c,d).mean() for d in (known,blind,flip)])
    result=np.mean(learned,axis=0)
    assert rates["informado"]==[100,100] and rates["invertido"]==[0,0]
    assert all(np.mean(rates[k])==50. for k in ("seguir","invertir"))
    assert result[0]>90 and result[1]<55 and result[2]<10
    return dict(scripts=rates,table_percent=result.tolist(),n_training_seeds=32,episodes_per_seed=32,
                public_control_games=5*len(batch),tabular_train_games=32*32*2,tabular_test_games=32*16*3)
