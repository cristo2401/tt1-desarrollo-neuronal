import numpy as np
import pytest
from base72 import digest
from juegos import support
from vidas_r4 import checkpoint
from analisis_progreso import curves, measure
from auditar_progreso import independent_decisions
from diseno_progreso import ARMS, CUTS, World, early, express, inherit, policies
from vidas_progreso import frozen_pair, simulate


def scores(x):
    return [[0,0],[x,x]]


def test_gate_boundary_and_counterfactual_independence():
    for d,expected in [(0,0),(-2,0),(14,1),(16,1),(1,None),(13.5,None)]:
        assert early(scores(d))==expected
        for after in (-10,0,4,30):
            dec=policies(scores(d),scores(after))
            assert [list(dec[a]) for a in ARMS]==independent_decisions(scores(d),scores(after))
            if expected is not None:
                assert dec["adaptativa"]==(4,expected)
    assert policies(scores(4),scores(3))["adaptativa"]==(16,0)
    assert policies(scores(4),scores(3.5))["adaptativa"]==(16,1)
    with pytest.raises(ValueError):
        early([[0,0],[np.nan,1]])


def test_rule_counts_and_symbol_balance():
    for scenario,correct,distinct in (("convergentes",2,2),("tres",3,3),("una",1,4),("dos",2,4)):
        for p in (40,41):
            labels=np.array([World(p,1,r,scenario).labels() for r in range(4)])
            assert all(len(set(y))==distinct for y in labels)
            mask=labels==np.arange(4)
            assert (mask.sum(0)==correct).all() and (mask.sum(1)==correct).all()
    assert len({World(41,0,r,'tres').address() for r in range(4)})==4


def test_scout_frozen_and_exact_r2_prefix():
    g,_,packet=inherit(1,'fijo',0)
    for scenario in ('arena','convergentes'):
        w=World(41,0,2,scenario)
        group=[express(g,w.birth(),packet,a) for a in (0,1)]
        start=[digest(c.sealed()) for c in group]
        v=frozen_pair(w,group)
        ref=support(w,g,packet)
        assert v['scores']==[x[:2] for x in ref['scores']]
        assert v['tapes']==[x[:2] for x in ref['tapes']]
        assert [digest(c.sealed()) for c in group]==start
        assert policies(v['scores'],v['scores'])['r2']==(4,ref['short'])


def test_auc_jumps_and_paid_training_mixture():
    y=np.zeros((7,len(CUTS)))
    y[2]=100
    y[6,:]=40
    y[6,2]=60
    y[6,3:]=80
    assert measure(y,4,0)[0]==pytest.approx((4*20+92*100)/96)
    # Mezcla 20,20,30,40,40 antes de adoptar la copia apagada en 16.
    assert measure(y,16,0)[0]==pytest.approx((4*20+4*25+4*35+4*40)/96)
    assert measure(y,16,1)[1:]==[80,80]


def test_charged_games_and_common_state():
    g,_,packet=inherit(0,'reciente',1)
    w=World(45,1,3,'tres')
    raw=simulate(w,g,packet)
    assert [end['phenotype']['member']['age'] for end in raw['end']]==[96,96,92,92,92,84,84]
    assert len(raw['probes'])==4 and all(len(v)==2 for v in raw['probes'])
    assert raw['trained'][0]!=raw['start'][5] and raw['trained'][1]!=raw['start'][6]
    y=curves(raw)
    for i,j in ((0,2),(2,5),(1,4),(4,6)):
        assert y[i,0]==y[j,0]
    assert y[2,1]==y[5,1] and y[4,1]==y[6,1]


def test_orphan_recovery_and_tamper_rejection(tmp_path):
    g,_,packet=inherit(2,'por_tasa',0)
    w=World(44,1,0,'convergentes')
    def make():
        return simulate(w,g,packet)
    raw,h=checkpoint(tmp_path,'run','registro',None,make)
    def forbid():
        pytest.fail('se repitió un expediente válido')
    _,again=checkpoint(tmp_path,'run','registro',None,forbid)
    assert h==again
    (tmp_path/'run.recibo.json').unlink()
    resumed,h2=checkpoint(tmp_path,'run','registro',None,make)
    assert digest(resumed)==digest(raw) and h==h2
    with pytest.raises(ValueError,match='recibo'):
        checkpoint(tmp_path,'run','distinto',None,forbid)
