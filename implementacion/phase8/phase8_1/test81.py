from dataclasses import replace

import numpy as np
import pytest

from access_r4 import visible_cue
from banks80 import arrow_game, view
from base72 import digest, load_json
from birth80 import MARGIN, RATE, decode, nacer
from cues_r3 import context
from diseno81 import ARMS, BANKS, RUNS, SIZE, founder, world
from evolucion81 import populate, rank_population, reflect, sample_slots
from neurodev_phase4.lineage.genealogy import Genealogy
from vida81 import arrow_cue, arrow_features, exam, lives, train_arrows
from escala80 import evaluate


def test_balance_and_disjoint_external_streams():
    for g in range(4):
        for bank in BANKS:
            assert sorted(world("seleccion",r,g,bank).order[0] for r in RUNS)==[0,0,0,1,1,1]
    for r in RUNS:
        for b in BANKS:
            w=[world("exterior",r,0,b,i) for i in (0,1)]
            assert [v.order[0] for v in w]==[0,1]
            assert len({v.panel for v in [*w,world("calibracion",r,0,b),world("seleccion",r,0,b)]})==4
        with pytest.raises(ValueError):
            world("exterior",r,3,"flechas")


def test_genetic_operators_and_pedigree():
    base=founder(0)
    first=[populate(0,a,0)[0] for a in ARMS]
    assert len({tuple(c.genome_hash for c in pop) for pop in first}) == 1
    g=Genealogy()
    g.register(base,"curva")
    for v in first[0]:
        g.register(v,"curva")
    record=dict(parents=[4,1],genomes=[c.to_dict() for c in first[0]])
    full,_=populate(0,"curva",1,record)
    slow,_=populate(0,"solo_tasa",1,record)
    rand,_=populate(0,"aleatoria",1,record)
    assert sum(c.birth_operation=="COPIA" for c in full)==2
    assert sum(c.parent_ids==(base.genome_id,) for c in rand)==6
    for a,b in zip(full,slow,strict=True):
        g.register(a,"curva")
        assert base.genome_id in g.ancestors(a.genome_id)
        assert a.values[RATE]==b.values[RATE] and b.values[MARGIN]==0
        assert all(x==0 for j,x in enumerate(a.values) if j not in (RATE,MARGIN))
        decode(a)
    assert [reflect(x) for x in (-3,-2,-1,0,1,2,3)]==[1.,0.,-1.,0.,1.,0.,-1.]
    assert len(set(sample_slots(0,1)))==2


def test_ranking_drift_constraints_and_ties():
    rows=[dict(auc=float(i),terminal=float(8-i),retention=60.) for i in range(8)]
    banks={b:dict(entries=[dict(r) for r in rows]) for b in BANKS}
    floors={b:50. for b in BANKS}
    banks["morpho"]["entries"][7]["retention"]=49.
    assert rank_population(0,1,"curva",banks,floors)[1][:2]==[6,5]
    assert rank_population(0,1,"terminal",banks,floors)[1][:2]==[0,1]
    drift=rank_population(0,1,"deriva",banks,floors)[1]
    for i,r in enumerate(banks["flechas"]["entries"]):
        r.update(auc=-i,retention=i)
    assert rank_population(0,1,"deriva",banks,floors)[1]==drift
    assert rank_population(0,1,"curva",banks,floors)[1][0] in (6,7)


def test_native_arrows_regression_and_public_obscuring():
    w=world("prueba",0,0,"flechas")
    child=nacer(founder(0),w.birth_seed)
    t=w.order[0]
    cue=arrow_cue(w,"original",t,0,"practica",0)
    model=view(child,cue)
    native=arrow_game(w.panel,w.unit,0,1,t,[model])[0]
    candidate=train_arrows(w,0,1,t,cue,[model])[0]
    for k in native:
        np.testing.assert_array_equal(native[k],candidate[k])
    levels=evaluate(w.panel,w.unit,0,0,t,[child])[0]
    rec=exam(w,"original",0,0,t,[child])[0]
    np.testing.assert_array_equal(rec["levels"],[r["score"] for r in levels.values()])
    assert rec["sha"]==levels["0.55"]["action_sha"]
    signs=[arrow_cue(w,"parcial",w.order[3],3,"practica",j) for j in range(12)]
    assert len(set(signs))>1
    assert all(visible_cue(arrow_features(c)[0])==c for c in signs)
    assert all(arrow_cue(w,"parcial",t,0,"practica",j)==cue for j in range(12))


def test_atomic_resume_and_frozen_twin(tmp_path):
    w=world("prueba",4,0,"flechas")
    members,_=populate(4,"curva",0)
    genes=[members[0],members[0]]
    home=tmp_path/"lote"
    result=lives(w,"parcial",genes,[True,False],home,"test")
    assert result["entries"][1]["events"]=={} and result["entries"][1]["max_stored"]==32
    before=load_json(home/"b3.recibo.json")
    (home/"b3.recibo.json").unlink()
    (home/"b4.recibo.json").unlink()
    assert digest(lives(w,"parcial",genes,[True,False],home,"test"))==digest(result)
    assert before["sha"]==load_json(home/"b3.recibo.json")["sha"]
    with pytest.raises(ValueError):
        lives(w,"parcial",genes,[False,False],home,"test")
    p=home/"b4.json.gz"
    p.write_bytes(p.read_bytes()+b'X')
    with pytest.raises(ValueError):
        lives(w,"parcial",genes,[True,False],home,"test")
