import base64
import numpy as np
import pytest
from arena70 import Arena,Layout
from base72 import digest,load_json
from birth80 import Child
from design_r2 import read_group
from vidas_r4 import checkpoint
from diseno84 import AUX,CUTS,OUT,PUBLIC_SEEDS,TAGS,indices
from vida84 import births,stream,PublicArena,segment
from auditor84 import history_test,referee,time_metric
from analisis84 import criterion,metrics,signflip


def test_threshold_birth_confirmation_and_censoring():
    for scores,expected in (([60]+[0]*24,(0,True)),([0]*25,(96,False)),([0]*24+[60],(96,False)),
                            ([0]*23+[60,60],(96,True)),([0,70,0,60,60]+[0]*20,(16,True))):
        assert criterion(scores)==time_metric(scores,60,96)==expected
    assert criterion([35.,28.,32.],30.,8)==(0,True)
    assert signflip(np.zeros(16))==1


def test_physical_bank_and_seats():
    for p in range(16):
        for side in (0,1):
            tr,te=[stream(PUBLIC_SEEDS,p,side,x) for x in (False,True)]
            assert len(tr)==96 and len(te)==32
            assert set(indices(p,side,False)).isdisjoint(indices(p,side,True))
            for rows in (tr,te):
                for a,b in zip(rows[::2],rows[1::2],strict=True):
                    assert (a['seat'],b['seat'])==(0,1) and a['root']==b['root'] and a['actor']!=b['actor']
                    assert a['scout']!=a['root']
                assert len({x['opponent'] for x in rows})==len(rows)


def test_native_body_clean_and_paired():
    row=load_json(OUT/'cohortes.json')['rows'][0]
    group,names,flags=births(row)
    assert len(group)==44 and flags.count(False)==1
    g0,late=group[names.index('g0')],group[names.index('reciente')]
    assert g0.birth_seed==late.birth_seed and g0 is not late
    assert all(c.member.age==0 and not c.member.memory and not c.cards.rows for c in group)
    assert [g['genome_id'] for g in row['genes']['g0']]!=[g['genome_id'] for g in row['genes']['reciente']]


def test_history_changes_credit_with_identical_observation():
    evidence=history_test()
    assert evidence['visible_identical'] and evidence['rewards']==[0,1] and evidence['restored']


def test_independent_referee_disallows_bad_tape_and_preserves_zero_sum():
    layout=Layout.seeded([12,12])
    actions=np.zeros((2,40),dtype=np.uint8);actions[1]=actions[0]//4+4*(actions[0]%4)
    gross,points=referee(layout,np.array([0,1]),actions)
    np.testing.assert_array_equal(points[0],points[1,::-1])
    assert (gross>=points).all()
    actions[0,1]=17
    with pytest.raises(AssertionError):
        referee(layout,np.array([0,1]),actions)


def test_public_resume_and_orphan_receipt(tmp_path):
    row=load_json(OUT/'cohortes.json')['rows'][1]
    engine=PublicArena(PUBLIC_SEEDS,23,1)
    def make():
        children,_,_=births(row)
        return segment(engine,children[:2],[True,True],0,4)
    first,h=checkpoint(tmp_path,'corte','sello',None,make)
    def refuse():
        pytest.fail('un checkpoint válido se volvió a entrenar')
    cached,h2=checkpoint(tmp_path,'corte','sello',None,refuse)
    assert h==h2 and digest(cached)==digest(first)
    (tmp_path/'corte.recibo.json').unlink()
    resumed,h2=checkpoint(tmp_path,'corte','sello',None,make)
    assert h==h2 and digest(resumed)==digest(first)
    for child in resumed['end']:
        assert Child.rehydrate(child).member.age==4
    with pytest.raises(ValueError,match='recibo'):
        checkpoint(tmp_path,'corte','otro',None,refuse)
