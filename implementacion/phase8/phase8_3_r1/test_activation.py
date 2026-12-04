from copy import deepcopy
import numpy as np
import pytest
from base72 import digest
from design_r3 import case
from diseno import ARMS,DELAY,PHYSICAL,World,bodies,inherit
from ensayo import choose,simulate,support
from estadistica import compute
from vidas_r4 import checkpoint


def test_support_boundaries_and_permutations():
    zeros=[0]*8
    assert choose([zeros,zeros])==0
    assert choose([zeros,[2]*6+[0,0]])==.5
    assert choose([zeros,[3]*6+[-1,-1]])==1
    assert choose([zeros,[9,9,9,9,0,0,0,0]])==.5
    matrix=np.array([zeros,[2,3,2,3,2,3,-1,-1]])
    assert choose(matrix)==choose(matrix.reshape(2,4,2)[:,[2,0,3,1],::-1].reshape(2,8))
    with pytest.raises(ValueError):
        choose([[0]*8,[np.nan]*8])


def test_paired_worlds_and_new_rotations():
    from motor82 import deck
    for p in (0,8,15):
        ww=[World(p,0,r,"rotadas") for r in (0,1)]
        assert [case(w.address(),p)["turn"] for w in ww]==[1,3]
        assert len({w.birth() for w in ww})==2
    w=World(0,1,1,"arena")
    support_ids={t.world for t in deck(w.address(),"soporte/juego",0,-1,0,4)}
    assert support_ids.isdisjoint(t.world for t in deck(w.address(),"practica/juego",0,-1,0,48))


def test_identical_packet_and_independent_bodies():
    w=World(40,0,0,"arena")
    g,cp,b=inherit(3,"reciente",0)
    group=bodies(g,cp,b,w)
    assert len(b)==128 and all(ch.genome.to_dict()==g.to_dict() and ch.birth_seed==w.birth() for ch in group)
    weights=np.frombuffer(b,"<f8").reshape(8,2)
    for name,scale in (("encendida",1),("apagada",0),("media",.5),("adulto",1),("sin_reservorio",1),("sin_basal",1)):
        c=group[PHYSICAL.index(name)]
        for matrix in c.member.views()[0]:
            np.testing.assert_array_equal(matrix,weights*scale)
    assert not group[4].member.memory and group[4].member.seen==0
    assert group[3].member.memory and not group[5].member.base.any()
    original=digest(group[3].sealed())
    group[5].member.body.heads[0].common+=1
    assert digest(group[3].sealed())==original


def test_decision_only_sees_observed_returns():
    g,cp,b=inherit(5,"fijo",1)
    w=World(35,1,0,"rotadas")
    raw=support(w,g,b)
    scores=[[np.frombuffer(bytes.fromhex(v),np.int8).reshape(40,2)[:,1].sum() for v in arm] for arm in raw["tapes"]]
    assert choose(scores)==raw["alpha"]
    assert digest(raw)==digest(support(w,g,b))


def test_integral_does_not_interpolate_across_activation():
    # Two frozen policies score 0 and 100; the gate turns on at 16.
    rows=[dict(score=0) for _ in PHYSICAL]
    for name in ("fija1","encendida"):
        rows[PHYSICAL.index(name)]={"score":100}
    data={"records":[deepcopy(rows) for _ in range(7)]}
    result=compute(data,1.,0.)
    chosen=result[ARMS.index("soporte")]
    wrong=result[ARMS.index("intercambio")]
    np.testing.assert_allclose(chosen,[100,100,(50*16+100*80)/96,100,100,50])
    assert wrong[2]==50*16/96 and wrong[4]==0


def test_actual_training_parity_and_orphan_checkpoint(tmp_path):
    g,cp,b=inherit(2,"por_tasa",0)
    w=World(33,0,1,"directas")
    def run():
        return simulate(w,g,cp,b)
    raw,signature=checkpoint(tmp_path,"vida","prueba",None,run)
    def forbid():
        pytest.fail("reentrenamiento de un checkpoint válido")
    saved,reused=checkpoint(tmp_path,"vida","prueba",None,forbid)
    assert reused==signature and digest(saved)==digest(raw)
    (tmp_path/"vida.recibo.json").unlink()
    resumed,replay=checkpoint(tmp_path,"vida","prueba",None,run)
    assert replay==signature and digest(resumed)==digest(raw)
    arrays=compute(resumed,0.,1.)
    np.testing.assert_array_equal(arrays[ARMS.index("soporte")],arrays[ARMS.index("fija0")])
    assert resumed["records"][0][0]==resumed["records"][0][3]
    assert [cp["phenotype"]["member"]["age"] for cp in resumed["end"][-3:]]==[80]*3
