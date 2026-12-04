from copy import deepcopy

import numpy as np
import pytest
from base72 import digest
from cues_r3 import practice_input
from design_r3 import seed
from vidas_r4 import checkpoint
from auditar_ocho import decisions, reconstruct_scout
from analisis_ocho import READINGS,measure
from diseno_ocho import ARMS,CUTS,World,decide,express,inherit,policies
from vidas_ocho import held_pair,simulate


def score(x):
    return [[0,0],[x,x]]


def test_decision_threshold_and_separation_from_controls():
    for x,y,expected in ((4,3,0),(4,3.5,1),(-2,-2,0),(0,0,0),(-4,-2,1)):
        assert decide(score(x),score(y))==expected
        for base in (-3,1,6,14):
            for reread in (0,20):
                plans=policies(score(x),score(y),score(base),score(reread))
                assert plans['r4']==(8,expected)
                assert [list(plans[k]) for k in ARMS]==decisions(x,y,base,reread)
    with pytest.raises(ValueError):
        decide(score(1),score(np.nan))


def test_map_balance_and_fresh_validation():
    for scenario,fixed,unique in (('tres',3,3),('convergentes',2,2),('dos',2,4),('una',1,4)):
        worlds=[World(44,1,r,scenario) for r in range(4)]
        labels=np.array([w.labels() for w in worlds])
        assert all(len(set(y))==unique for y in labels)
        assert np.all((labels==np.arange(4)).sum(1)==fixed)
        assert np.all((labels==np.arange(4)).sum(0)==fixed)
        for w in worlds:
            assert seed(w.address(),w.pod,'practica',7,0)!=seed(w.address(),w.pod,'practica',7,3)
            first=practice_input(w.address(),w.pod,0,7,0)
            held=practice_input(w.address(),w.pod,0,7,6)
            assert not np.array_equal(first[1],held[1])


def test_frozen_read_uses_only_heldout_pair():
    g,_,packet=inherit(4,'reciente',1)
    w=World(46,1,2,'arena')
    twins=[express(g,w.birth(),packet,a) for a in (0,1)]
    initial=[c.sealed() for c in twins]
    assert held_pair(w,twins)==held_pair(w,twins)
    assert digest([c.sealed() for c in twins])==digest(initial)


def test_paid_mixture_depends_on_actual_budget():
    y=np.zeros((9,len(CUTS)))
    y[4]=100
    y[5]=20
    y[6]=80
    y[8]=40
    assert measure(y,8,1)[0]==pytest.approx((8*50+88*80)/96)
    assert measure(y,4,1)[0]==pytest.approx((4*50+92*100)/96)
    assert measure(y,16,0)[0]==pytest.approx(16*20/96)
    assert measure(y,8,0)[1:]==[20,20]


def test_native_updates_handoff_and_control_replay():
    from vidas_progreso import simulate as previous
    g,_,packet=inherit(2,'fijo',0)
    w=World(47,0,0,'convergentes')
    raw=simulate(w,g,packet)
    reconstruct_scout(w,raw,g,packet)
    assert [c['phenotype']['member']['age'] for c in raw['trained']]==[2,2]
    assert [c['phenotype']['member']['age'] for c in raw['end']]==[96,96,92,92,92,90,90,84,84]
    prev=previous(w,g,packet)
    assert raw['decisions']['r3']==prev['decisions']['adaptativa']
    assert raw['decisions']['r2']==prev['decisions']['r2']
    assert digest(prev['end'])==digest([raw['end'][i] for i in [0,1,2,3,4,7,8]])
    assert raw['selection_at_8']==decide(raw['online']['scores'],raw['held']['scores'])
    altered=deepcopy(raw)
    altered['diagnostic']['scores']=score(500)
    assert policies(*(altered[key]['scores'] for key in READINGS[:4]))==raw['decisions']


def test_interrupted_checkpoint_replay(tmp_path):
    g,_,packet=inherit(3,'por_tasa',0)
    w=World(48,0,2,'tres')
    def make():
        return simulate(w,g,packet)
    first,h=checkpoint(tmp_path,'vida','contrato',None,make)
    def refuse():
        pytest.fail('se repitió un checkpoint válido')
    _,again=checkpoint(tmp_path,'vida','contrato',None,refuse)
    assert h==again
    (tmp_path/'vida.recibo.json').unlink()
    recovered,h2=checkpoint(tmp_path,'vida','contrato',None,make)
    assert h==h2 and digest(first)==digest(recovered)
    with pytest.raises(ValueError,match='recibo'):
        checkpoint(tmp_path,'vida','otro',None,refuse)
