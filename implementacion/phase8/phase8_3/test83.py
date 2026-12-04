from dataclasses import replace
import numpy as np
import pytest
from base72 import digest
from birth80 import Child, RATE, MARGIN
from canales83 import implant,packages,prepare,trial
from design82 import World
from design83 import MUTANTS,VERSION,donor,lineage,roster
from diseno81 import alleles
from genes83 import descriptor,distance,public_probes
from judge82 import public_set
from motor82 import Unit,births,deck,life_block
from stats83 import contribution


def test_parentage_and_matched_mutations():
    from design83 import history,rng
    from evolucion81 import reflect
    genes,idx,paths=roster(7,"por_tasa",1)
    assert len(paths)==2 and len(idx)==92
    for slot,path in paths.items():
        j=int(slot)
        assert path==lineage(7,"por_tasa",1,j)[1] and path[0][1]==path[1][0] and path[1][1]==path[2][0]
        late=history(7,"por_tasa",2)[1]["offspring"][j]
        assert path[0][0]==late["genome_id"]
        for epoch in ("G0","G3"):
            g=genes[idx[f"v/{j}/{epoch}/base"]]
            deltas=rng("innovaciones",7,1,j).normal(0,[.3,.45],size=(MUTANTS,2))
            for i,noise in enumerate(deltas):
                mutated=genes[idx[f"v/{j}/{epoch}/{i}"]]
                assert [mutated.values[k] for k in [RATE,MARGIN]]==[reflect(g.values[k]+dv) for k,dv in zip((RATE,MARGIN),noise,strict=True)]


def test_reciprocal_identical_behavior_in_practice():
    genes,idx,_=roster(4,"reciente",0)
    base=genes[idx["f/1/10"]]
    other=replace(base,genome_id="prueba-implante",parent_ids=("prueba-fundador",),birth_operation="IMPLANTE")
    assert base.to_dict()!=other.to_dict()
    u=Unit(World("8.3/test/reciproca",90,0,0,0),[base,other],["plastico"]*2,public_set(0))
    raw=life_block([u],births([u]),0)
    a,b=raw["rows"]
    assert a["tape"]==b["tape"] and a["checkpoint"]["phenotype"]==b["checkpoint"]["phenotype"]
    assert all(r["records"][0]==r["records"][1] for r in raw["exams"])


def test_preparation_isolated_and_equal_bytes():
    p,m,s=0,"reciente",0
    gene,cp=donor(p,m,s)
    group,log=prepare(p,m,s)
    assert [c.member.age for c in group]==[0,480,0,0]
    assert all(ch.genome.to_dict()==gene.to_dict() for ch in group)
    assert log["bytes"][2:]==[128]*2 and len(group[1].member.memory)==len(cp["phenotype"]["member"]["memory"])
    for ch,i in zip(group[2:],[log["selected"],log["random"]],strict=True):
        data=packages(Child.rehydrate(cp))[i][1]
        assert np.array_equal(ch.member.views()[0][0],np.frombuffer(data,"<f8").reshape(8,2))
        assert not ch.member.memory and not ch.cards.rows
    group[2].member.body.heads[0].live[0][0]+=777
    assert digest(group[3].sealed())==log["start"][3]
    with pytest.raises((ValueError,AssertionError)):
        implant(group[0],b"incorrecto")


def test_different_rule_counterfactual_and_no_test_feedback():
    group,log=prepare(7,"fijo",1)
    from copy import deepcopy
    first=[Child.rehydrate(ch.sealed()) for ch in group]
    before=deepcopy(log)
    res=trial(123,1,"flechas",first)
    assert before==log and [digest(c.sealed()) for c in group]==log["start"]
    assert all(len(rows)==4 and all("hits" in r for r in rows) for rows in res["records"])
    assert [cp["phenotype"]["member"]["age"] for cp in res["end"]]==[96,576,96,96]


def test_descriptors_read_probabilities_on_common_observations():
    w=World("8.3/prueba",17,0,0,0)
    cues,x=public_probes(w)
    g=roster(1,"fijo",0)[0][0]
    c=Child(g,0)
    before=digest(c.sealed())
    a=descriptor(c,cues,x)
    np.testing.assert_allclose(a[0].sum(-1),1)
    np.testing.assert_allclose(distance([a,a]),[0,0])
    assert digest(c.sealed())==before
    c.member.body.heads[0].live[0][0]+=2
    assert distance([a,descriptor(c,cues,x)])[0]>0


def test_additive_partition_and_interaction():
    out=contribution(np.array([[5.,7.,4.,10.],[9.,9.,9.,9.]]))
    np.testing.assert_allclose(out,[[5.,4.,1.,4.],[0.,0.,0.,0.]])
    np.testing.assert_allclose(out[:,0],out[:,1]+out[:,2])


def test_map_partitions_and_seats():
    p,s=2,1
    worlds=[World(VERSION+"/genes",p,0,s,rep).address() for rep in range(4)]
    worlds.extend((f"{VERSION}/transmision/{p}/{s}/familiar",f"{VERSION}/desarrollo/{p}/{s}"))
    seen=set()
    for addr in worlds:
        for channel in ("practica/juego","examen/juego","practica/observacion","sonda-conductual/juego"):
            batch=deck(addr,channel,0,0,0,8)
            keys={v.world for v in batch}|{v.actor for v in batch}|{v.rival for v in batch}
            assert len(keys)==40 and seen.isdisjoint(keys)
            assert all(a.world==b.world and (a.seat,b.seat)==(0,1) for a,b in zip(batch[::2],batch[1::2],strict=True))
            seen.update(keys)
